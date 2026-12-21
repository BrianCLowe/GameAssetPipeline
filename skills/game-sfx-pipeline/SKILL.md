---
name: game-sfx-pipeline
description: >-
  Generates, acoustically masters, and audits game sound effects using ElevenLabs
  (eleven_text_to_sound_v3 + pcm_44100 WAV) and scripts/sfx_qa_master.py. Enforces
  role-based RMS normalization, ear-fatigue de-harshing, mandatory listening audits,
  and the "One Atomic Sound Per Prompt" rule.
---

# Game SFX Pipeline & Acoustic QA Standard

Production-tested workflow for generating crisp, punchy, non-fatiguing game sound effects ready for Unreal Engine 5.x (or any game engine).

## 1. Model & Format Rules
- **Model:** Pin `model_id="eleven_text_to_sound_v3"` for clean transients, chimes, and strong prompt adherence.
- **Uncompressed PCM:** Request `output_format="pcm_44100"` and wrap into 16-bit 44.1 kHz mono `.wav` (avoids MP3 encoder-padding onset lag and imports cleanly into UE 5.x). Fall back to `mp3_44100_192` + `ffmpeg` only if an account tier restricts PCM.

## 2. One Atomic Sound Per Prompt (Never Stack Sequential Events!)
- **NEVER** cram two sequential acoustic events into one short prompt (e.g., *"wooden chute gate clack immediately followed by a cow moo"* or *"whip snap then guitar chord"*). Stacking forces the model to rush, clip, or garble the hero sound (turning a natural 3s cow moo into a 1s bark).
- Generate **one clean, atomic sound per `.wav`** at its **real-world natural duration**:
  - Mechanical clicks / latches / gate clacks: `0.5–0.85s`
  - UI pops / piece drops / swaps: `0.3–0.6s`
  - Organic animal vocalizations / bells / chord tails: `2.0–3.0s`
- **Layer or stagger in-engine** (play simultaneously, stagger by `0.10–0.30s` via timer, or combine in a SoundCue/MetaSound) for crisp fidelity, independent volume control, and easy per-layer variation.

## 3. Multi-Take Generation & Role-Based Mastering (`scripts/sfx_qa_master.py`)
Generate **2–3 takes** per slot and master every take through `scripts/sfx_qa_master.py`:
- Trims leading dead silence to `< 10 ms` onset with click-free raised-cosine micro-fades (`3 ms` in, `18–45 ms` out).
- Removes DC offset + applies `30 Hz` sub-sonic high-pass.
- Detects `2.5–6.0 kHz` ear-fatigue harshness (`> 34%` energy share) and attenuates smoothly.
- Normalizes **Active RMS** by gameplay role (`--role` CLI choices: `ui`, `subtle`, `match` / `gameplay`, `fanfare` / `hero`) with soft-knee peak limiting:
  - **`--role ui`** / **`--role subtle`** (select, swap, click, drop, invalid): **`-20.0 dBFS`** active RMS, peak ≤ `-2.0 dBFS`
  - **`--role match`** / **`--role gameplay`** (clear, hit, pickup, chute): **`-17.0 dBFS`** active RMS, peak ≤ `-1.5 dBFS`
  - **`--role fanfare`** / **`--role hero`** (combo, objective clear, win, stampede): **`-15.0 dBFS`** active RMS, peak ≤ `-1.0 dBFS`
  ```powershell
  python scripts\sfx_qa_master.py --master raw_take.wav mastered.wav --role gameplay
  python scripts\sfx_qa_master.py --audit Content\Audio\SFX
  ```

## 4. Mandatory Direct Listening Audit
- **Always listen to every candidate `.wav`** directly (`read_file`) before promoting to `Content/` or importing into Unreal Engine.
- Reject and re-roll any clip that sounds clipped, shrill, hissy, muddy, or off-prompt.
- **Prompt Words to Avoid for Frequent UI SFX:** `"brass latch"`, `"dinner bell"`, `"sparkle"`, `"air puff"`, `"crystalline hologram ping"`, `"sub-bass thump"` (alone). Prefer warm midrange anchors (`"polished carved rosewood"`, `"wooden marimba"`, `"plucked harp"`, `"celesta"`, `"rounded sine-marimba synth"`, `"damped electromagnetic thud"`, `"weathered dry timber"`).
