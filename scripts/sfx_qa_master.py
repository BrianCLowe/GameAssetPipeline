"""
GameAssetPipeline — Audio Acoustic QA & Role-Based Mastering Tool

Analyzes and masters game SFX WAV files so every theme pack has:
  - Snappy, zero-lag onset (< 10 ms to transient) with click-free micro-fade
  - Tight, natural tail trim with smooth fade-out
  - Consistent role-based perceived loudness (Active RMS) across all SFX slots
  - Automatic detection & gentle bell-EQ taming of 2.5-6.0 kHz ear-fatigue harshness
  - Transparent soft-knee peak limiting (zero digital clipping)
  - Clean 44.1 kHz 16-bit PCM WAV output ready for Unreal Engine 5.8/5.9

Usage:
  python sfx_qa_master.py --audit Content/Audio/SFX
  python sfx_qa_master.py --master raw.wav out.wav --role ui
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal


# Role-based loudness targets (active RMS dBFS and peak ceiling dBFS)
ROLE_TARGETS: dict[str, dict[str, float]] = {
    "ui": {
        "rms_db": -20.0,
        "peak_db": -2.0,
        "max_dur_s": 1.2,
    },
    "subtle": {
        "rms_db": -20.0,
        "peak_db": -2.0,
        "max_dur_s": 1.4,
    },
    "match": {
        "rms_db": -17.0,
        "peak_db": -1.5,
        "max_dur_s": 1.8,
    },
    "gameplay": {
        "rms_db": -17.0,
        "peak_db": -1.5,
        "max_dur_s": 1.8,
    },
    "fanfare": {
        "rms_db": -15.0,
        "peak_db": -1.0,
        "max_dur_s": 4.0,
    },
    "hero": {
        "rms_db": -15.0,
        "peak_db": -1.0,
        "max_dur_s": 4.0,
    },
}


@dataclass
class AudioMetrics:
    path: str
    sample_rate: int
    channels: int
    duration_s: float
    onset_ms: float
    active_rms_db: float
    overall_rms_db: float
    peak_db: float
    crest_db: float
    centroid_hz: float
    harsh_ratio: float      # fraction of spectral energy in 2.5 - 6.0 kHz
    screech_peak_hz: float  # strongest frequency in 2.2 - 7.5 kHz
    screech_ratio: float    # peak bin / median energy in 2.2 - 7.5 kHz
    dc_offset: float
    clipped_samples: int
    flags: list[str]


def db_to_lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def lin_to_db(val: float, floor: float = -120.0) -> float:
    if val <= 1e-12:
        return floor
    return max(floor, 20.0 * math.log10(val))


def read_wav_float(path: str | Path) -> tuple[np.ndarray, int]:
    """Read 16-bit, 24-bit, or 32-bit PCM WAV as float64 array shape (N, C) in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 3:
        # 24-bit signed little-endian
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
        data = ints.astype(np.float64) / 8388608.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} bytes in {path}")

    data = data.reshape(-1, nch)
    return data, sr


def write_wav_pcm16(path: str | Path, audio: np.ndarray, sr: int) -> None:
    """Write float array (N,) or (N, C) in [-1, 1] to 16-bit PCM WAV."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be > 0, got {sr}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 1:
        audio = audio[:, None]
    clean = np.nan_to_num(audio.astype(np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(clean, -0.999969, 0.999969)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(audio.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def pcm_bytes_to_wav(raw_pcm: bytes, out_path: str | Path, sr: int = 44100, channels: int = 1) -> None:
    """Wrap raw 16-bit signed little-endian PCM bytes into a standard WAV file."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    # Ensure even byte count
    if len(raw_pcm) % (2 * channels) != 0:
        raw_pcm = raw_pcm[: len(raw_pcm) - (len(raw_pcm) % (2 * channels))]
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw_pcm)


def analyze_audio(audio: np.ndarray, sr: int, path_label: str = "") -> AudioMetrics:
    """Compute acoustic QA telemetry for a sound effect."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be > 0, got {sr}")
    if audio.ndim == 1:
        audio = audio[:, None]
    audio = np.asarray(audio, dtype=np.float64)
    n_samples, nch = audio.shape
    dur_s = n_samples / float(sr)

    if n_samples == 0 or nch == 0:
        return AudioMetrics(
            path=path_label,
            sample_rate=sr,
            channels=nch,
            duration_s=0.0,
            onset_ms=0.0,
            active_rms_db=-120.0,
            overall_rms_db=-120.0,
            peak_db=-120.0,
            crest_db=0.0,
            centroid_hz=0.0,
            harsh_ratio=0.0,
            screech_peak_hz=0.0,
            screech_ratio=1.0,
            dc_offset=0.0,
            clipped_samples=0,
            flags=["SILENT"],
        )

    # Max-magnitude per-channel DC offset (avoids L/R cancellation)
    ch_means = np.mean(audio, axis=0)
    dc = float(ch_means[int(np.argmax(np.abs(ch_means)))])

    abs_env = np.max(np.abs(audio), axis=1)
    peak = float(np.max(abs_env))
    peak_db = lin_to_db(peak)
    clipped = int(np.sum(np.abs(audio) >= 0.995))

    # Multi-channel RMS directly over audio ** 2 across (samples, channels)
    overall_rms = float(np.sqrt(np.mean(audio ** 2)))
    overall_rms_db = lin_to_db(overall_rms)

    # Frame-based multi-channel RMS (10 ms windows, 5 ms hop) for active RMS
    win = max(64, int(sr * 0.010))
    hop = max(32, int(sr * 0.005))
    if n_samples >= win:
        n_frames = 1 + (n_samples - win) // hop
        idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
        sample_pow = np.mean(audio ** 2, axis=1)
        frame_rms = np.sqrt(np.mean(sample_pow[idx], axis=1))
        max_frame_rms = float(np.max(frame_rms))
        # Active frames: within 24 dB of peak frame AND above -50 dBFS
        thresh = max(db_to_lin(-50.0), max_frame_rms * db_to_lin(-24.0))
        active = frame_rms[frame_rms >= thresh]
        active_rms = float(np.sqrt(np.mean(active ** 2))) if len(active) > 0 else overall_rms
    else:
        active_rms = overall_rms
    active_rms_db = lin_to_db(active_rms)
    crest_db = peak_db - active_rms_db

    # Onset latency: first sample exceeding max(-42 dBFS, peak - 28 dB) on max-abs channel envelope
    onset_thresh = max(db_to_lin(-42.0), peak * db_to_lin(-28.0))
    above = np.where(abs_env >= onset_thresh)[0]
    onset_ms = (float(above[0]) / sr * 1000.0) if len(above) > 0 else dur_s * 1000.0

    # Spectral analysis via mean of per-channel Welch PSDs (no out-of-phase cancellation or short-clip warning)
    nperseg = min(4096, n_samples)
    if nperseg >= 2:
        freqs, psd_ch = signal.welch(audio, fs=sr, nperseg=nperseg, scaling="spectrum", axis=0)
        psd = np.mean(psd_ch, axis=1)
    else:
        freqs = np.array([0.0], dtype=np.float64)
        psd = np.array([0.0], dtype=np.float64)
    total_energy = float(np.sum(psd)) + 1e-18
    centroid_hz = float(np.sum(freqs * psd) / total_energy)

    # Harshness band (2.5 - 6.0 kHz) energy share
    harsh_mask = (freqs >= 2500.0) & (freqs <= 6000.0)
    harsh_ratio = float(np.sum(psd[harsh_mask]) / total_energy)

    # Narrowband whistle/screech check (2.2 - 7.5 kHz)
    screech_mask = (freqs >= 2200.0) & (freqs <= 7500.0)
    if np.any(screech_mask):
        s_psd = psd[screech_mask]
        s_freqs = freqs[screech_mask]
        peak_i = int(np.argmax(s_psd))
        screech_peak_hz = float(s_freqs[peak_i])
        med = float(np.median(s_psd)) + 1e-18
        screech_ratio = float(s_psd[peak_i] / med)
    else:
        screech_peak_hz = 0.0
        screech_ratio = 1.0

    flags: list[str] = []
    if peak_db < -35.0 or active_rms_db < -45.0:
        flags.append("SILENT")
    elif active_rms_db < -26.0:
        flags.append("TOO_QUIET")
    elif active_rms_db > -11.0:
        flags.append("TOO_LOUD")

    if clipped > 8:
        flags.append("CLIPPING")
    if onset_ms > 25.0:
        flags.append(f"SLOW_ONSET({onset_ms:.0f}ms)")
    if harsh_ratio > 0.36:
        flags.append(f"HARSH({harsh_ratio * 100:.0f}%)")
    if screech_ratio > 80.0 and harsh_ratio > 0.22:
        flags.append(f"PIERCING({screech_peak_hz:.0f}Hz)")
    if abs(dc) > 0.02:
        flags.append("DC_OFFSET")

    return AudioMetrics(
        path=path_label,
        sample_rate=sr,
        channels=nch,
        duration_s=dur_s,
        onset_ms=onset_ms,
        active_rms_db=active_rms_db,
        overall_rms_db=overall_rms_db,
        peak_db=peak_db,
        crest_db=crest_db,
        centroid_hz=centroid_hz,
        harsh_ratio=harsh_ratio,
        screech_peak_hz=screech_peak_hz,
        screech_ratio=screech_ratio,
        dc_offset=dc,
        clipped_samples=clipped,
        flags=flags,
    )


def _peaking_eq_biquad(sr: int, center_hz: float, q: float, gain_db: float) -> tuple[np.ndarray, np.ndarray]:
    """Audio EQ Cookbook peaking bell filter."""
    if sr <= 0 or not (0.0 < center_hz < 0.45 * sr):
        raise ValueError(f"Peaking EQ center_hz={center_hz} out of safe range (0, {0.45 * sr}) for sr={sr}")
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * center_hz / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A

    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def _high_shelf_biquad(sr: int, freq_hz: float, gain_db: float, slope: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Audio EQ Cookbook high-shelf filter."""
    if sr <= 0 or not (0.0 < freq_hz < 0.45 * sr):
        raise ValueError(f"High-shelf freq_hz={freq_hz} out of safe range (0, {0.45 * sr}) for sr={sr}")
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(A) * alpha

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha

    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def soft_limit(audio: np.ndarray, ceiling_db: float) -> np.ndarray:
    """Transparent soft-knee limiter capping peaks smoothly at ceiling_db."""
    ceil = db_to_lin(ceiling_db)
    knee_start = ceil * 0.72
    out = audio.copy()
    mag = np.abs(out)
    over = mag > knee_start
    if np.any(over):
        excess = (mag[over] - knee_start) / (ceil - knee_start)
        limited = knee_start + (ceil - knee_start) * np.tanh(excess)
        out[over] = np.sign(out[over]) * limited
    return np.clip(out, -ceil, ceil)


def master_audio(
    audio: np.ndarray,
    sr: int,
    role: str = "ui",
    target_sr: int = 44100,
    max_duration_s: Optional[float] = None,
    deharsh: bool = True,
) -> tuple[np.ndarray, int, list[str]]:
    """
    Master a raw game SFX clip:
      1. Resample to 44.1 kHz if needed
      2. DC removal + gentle 30 Hz sub-sonic high-pass
      3. Snappy onset trim (< 5 ms pre-roll) + tail silence trim
      4. Adaptive 2.5-6 kHz harshness / screech taming
      5. Role-based active RMS loudness normalization + soft-knee peak limiter
      6. Click-free raised-cosine micro-fades
    """
    notes: list[str] = []
    if sr <= 0:
        raise ValueError(f"Input sample rate must be > 0, got {sr}")
    if target_sr <= 0:
        raise ValueError(f"Target sample rate must be > 0, got {target_sr}")
    if role not in ROLE_TARGETS:
        raise ValueError(f"Unknown role '{role}'. Choose from {list(ROLE_TARGETS.keys())}")
    cfg = ROLE_TARGETS[role]
    if max_duration_s is None:
        max_duration_s = cfg["max_dur_s"]
    if not math.isfinite(max_duration_s) or max_duration_s <= 0.0:
        raise ValueError(f"max_duration_s must be finite and > 0, got {max_duration_s}")

    if audio.ndim == 1:
        audio = audio[:, None]
    x = np.nan_to_num(audio.astype(np.float64), nan=0.0, posinf=1.0, neginf=-1.0).copy()
    if x.shape[0] == 0 or x.shape[1] == 0:
        notes.append("REJECT_EMPTY")
        return x, target_sr, notes

    # 1. Resample to 44.1 kHz if needed
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        x = signal.resample_poly(x, target_sr // g, sr // g, axis=0)
        notes.append(f"resampled {sr}->{target_sr}")
        sr = target_sr

    # 2. Remove DC offset + gentle 30 Hz high-pass
    x -= np.mean(x, axis=0, keepdims=True)
    if 30.0 < 0.45 * sr and x.shape[0] > 64:
        sos_hp = signal.butter(2, 30.0, btype="highpass", fs=sr, output="sos")
        x = signal.sosfiltfilt(sos_hp, x, axis=0)

    # Check if silent
    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        notes.append("REJECT_SILENT")
        return x, sr, notes

    # 3. Trim leading & trailing silence
    mono_abs = np.max(np.abs(x), axis=1)
    # Onset threshold: max(-42 dBFS, peak - 28 dB), capped at peak * 0.5 for quiet recordings
    onset_thresh = min(peak * 0.5, max(db_to_lin(-42.0), peak * db_to_lin(-28.0)))
    above_onset = np.where(mono_abs >= onset_thresh)[0]
    if len(above_onset) > 0:
        pre_roll = int(sr * 0.004)  # 4 ms pre-roll
        start_idx = max(0, int(above_onset[0]) - pre_roll)
    else:
        start_idx = 0

    # Tail threshold: max(-54 dBFS, peak - 44 dB), capped at peak * 0.25 for quiet tails
    tail_thresh = min(peak * 0.25, max(db_to_lin(-54.0), peak * db_to_lin(-44.0)))
    above_tail = np.where(mono_abs >= tail_thresh)[0]
    if len(above_tail) > 0:
        tail_pad = int(sr * 0.090)  # 90 ms natural decay cushion
        end_idx = min(x.shape[0], int(above_tail[-1]) + tail_pad)
    else:
        end_idx = x.shape[0]

    if end_idx > start_idx + max(1, int(sr * 0.005)):
        x = x[start_idx:end_idx]

    # Cap excessive trailing duration cleanly
    max_samples = max(1, int(sr * max_duration_s))
    if x.shape[0] > max_samples:
        x = x[:max_samples]
        notes.append(f"capped {max_duration_s:.2f}s")

    # 4. Adaptive de-harshing if 2.5-6 kHz energy is excessive or screechy (single-pass causal lfilter: accurate gain, zero pre-ringing)
    if deharsh and x.shape[0] > 256:
        pre_m = analyze_audio(x, sr)
        if pre_m.harsh_ratio > 0.34 or (pre_m.screech_ratio > 70.0 and pre_m.harsh_ratio > 0.20):
            # Target the dominant harsh frequency (clamped to 2.6-5.5 kHz)
            center = min(5500.0, max(2600.0, pre_m.screech_peak_hz if pre_m.screech_peak_hz > 0 else 3800.0))
            cut_db = -5.0 if pre_m.harsh_ratio > 0.45 else -3.5
            applied_eq = False
            if center < 0.45 * sr:
                b, a = _peaking_eq_biquad(sr, center_hz=center, q=1.3, gain_db=cut_db)
                x = signal.lfilter(b, a, x, axis=0)
                applied_eq = True
            # Add a subtle warm high-shelf roll-off if still bright above 7 kHz
            if pre_m.centroid_hz > 4200.0 and 6800.0 < 0.45 * sr:
                bh, ah = _high_shelf_biquad(sr, freq_hz=6800.0, gain_db=-2.5)
                x = signal.lfilter(bh, ah, x, axis=0)
                applied_eq = True
            if applied_eq:
                notes.append(f"de-harshed({center:.0f}Hz {cut_db:+.1f}dB)")

    # 5. Role-based active RMS loudness normalization + transparent soft-knee limiting
    m = analyze_audio(x, sr)
    target_rms_db = cfg["rms_db"]
    peak_ceil_db = cfg["peak_db"]

    if m.active_rms_db > -80.0:
        gain_db = target_rms_db - m.active_rms_db
        # Cap boost to +18 dB so noise floors don't explode
        gain_db = max(-24.0, min(18.0, gain_db))
        x = x * db_to_lin(gain_db)
        notes.append(f"gain {gain_db:+.1f}dB")

    # Soft-limit peaks to role ceiling
    if float(np.max(np.abs(x))) > db_to_lin(peak_ceil_db):
        x = soft_limit(x, peak_ceil_db)
        # Re-check active RMS after limiting (one gentle makeup pass if limiter pulled it down >1.5 dB)
        m2 = analyze_audio(x, sr)
        delta = target_rms_db - m2.active_rms_db
        if delta > 1.5:
            x = soft_limit(x * db_to_lin(min(delta, 4.0)), peak_ceil_db)

    # 6. Click-free raised-cosine micro-fades (3 ms in, 18-35 ms out)
    fade_in_n = min(int(sr * 0.003), x.shape[0] // 8)
    if fade_in_n > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in_n)))
        x[:fade_in_n] *= ramp_in[:, None]

    fade_out_s = 0.045 if x.shape[0] > int(sr * 0.35) else 0.018
    fade_out_n = min(int(sr * fade_out_s), x.shape[0] // 3)
    if fade_out_n > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out_n)))
        x[-fade_out_n:] *= ramp_out[:, None]

    return x, sr, notes


def format_metrics_table(rows: list[AudioMetrics]) -> str:
    header = (
        f"{'File':<32} {'SR':>5} {'Ch':>2} {'Dur':>5} {'Onset':>6} "
        f"{'ActRMS':>7} {'Peak':>6} {'Cent':>6} {'Harsh':>6}  Flags"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in rows:
        name = Path(m.path).name
        flag_str = ", ".join(m.flags) if m.flags else "OK"
        lines.append(
            f"{name:<32} {m.sample_rate:>5} {m.channels:>2} "
            f"{m.duration_s:>4.2f}s {m.onset_ms:>5.1f}ms "
            f"{m.active_rms_db:>6.1f}dB {m.peak_db:>5.1f}dB "
            f"{m.centroid_hz:>5.0f}Hz {m.harsh_ratio * 100:>5.1f}%  {flag_str}"
        )
    return "\n".join(lines)


def audit_directory(directory: str | Path) -> list[AudioMetrics]:
    d = Path(directory)
    wavs = sorted(d.rglob("*.wav"))
    results: list[AudioMetrics] = []
    for w in wavs:
        audio, sr = read_wav_float(w)
        results.append(analyze_audio(audio, sr, str(w)))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Game SFX Acoustic QA & Role-Based Mastering")
    parser.add_argument("--audit", type=str, help="Audit all .wav files in a directory (recursively)")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 in --audit if any audited file has QA flags")
    parser.add_argument("--master", nargs=2, metavar=("IN_WAV", "OUT_WAV"), help="Master a single WAV file")
    parser.add_argument("--role", type=str, default="ui", choices=list(ROLE_TARGETS.keys()))
    parser.add_argument("--max-dur", type=float, default=None)
    parser.add_argument("--no-deharsh", action="store_true")
    args = parser.parse_args()

    if args.audit:
        rows = audit_directory(args.audit)
        if not rows:
            print(f"No .wav files found in {args.audit}")
            return 1
        print(format_metrics_table(rows))
        if args.strict and any(m.flags for m in rows):
            return 1
        return 0

    if args.master:
        in_p, out_p = args.master
        audio, sr = read_wav_float(in_p)
        before = analyze_audio(audio, sr, in_p)
        try:
            mastered, out_sr, notes = master_audio(
                audio, sr, role=args.role, max_duration_s=args.max_dur, deharsh=not args.no_deharsh
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if "REJECT_SILENT" in notes or "REJECT_EMPTY" in notes:
            print("BEFORE:")
            print(format_metrics_table([before]))
            print("REJECTED:", ", ".join(notes), file=sys.stderr)
            return 1
        write_wav_pcm16(out_p, mastered, out_sr)
        after = analyze_audio(mastered, out_sr, out_p)
        print("BEFORE:")
        print(format_metrics_table([before]))
        print("AFTER:")
        print(format_metrics_table([after]))
        print("NOTES:", ", ".join(notes) if notes else "none")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
