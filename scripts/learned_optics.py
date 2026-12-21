"""
GameAssetPipeline - Tier-2 "Learned Optics" sidecar (docs/agent-data-optics-plan.md section 5.2 / Milestone 3)

Frozen, deterministic learned-model lenses that catch "lovely 2D noblewoman -> melted 3D gargoyle"
failures that pure geometry metrics miss. Runs ONLY inside the dedicated GPU venv:

    pwsh scripts/setup_learned_optics.ps1          # creates .venv-optics (Python 3.12, torch cu130, onnxruntime-gpu)
    .venv-optics\\Scripts\\python.exe scripts/learned_optics.py --selftest

Usage:
    python scripts/learned_optics.py character --roi-dir <dir> [--ref-face concept/views/01_front.png]
        [--style realistic|stylized] [--out-dir <dir>] [--thresholds scripts/optics_thresholds.json]
        [--strict] [--device cuda|cpu] [--server http://127.0.0.1:8791] [--debug]
    python scripts/learned_optics.py --serve 127.0.0.1:8791     # warm FastAPI worker (POST /character, GET /health)
    python scripts/learned_optics.py --selftest                 # load every model, print providers + timings
    python scripts/data_optics.py character --roi-dir ...       # same, via the unified router

ROI input contract (written by scripts/mesh_qa_inspect.py; every file optional -> `skipped` with reason):
    <roi-dir>/roi_manifest.json (optional; filenames are globbed when absent)
    face_{front|l35|r35|p90}_{clay|matcap|pbr|normal}.png   512x512 RGBA, alpha = coverage
        `normal` = CAMERA-space normals, RGB = 0.5*n+0.5, Blender/OpenGL camera (+X right, +Y up, +Z to camera)
    hand_{l|r}_{clay|pbr}.png

Lenses / flags (thresholds: scripts/optics_thresholds.json -> learned_optics.{realistic|stylized}, PROVISIONAL):
    FACE_DETECTION_COLLAPSE        insightface SCRFD det_score on front PBR (+ front matcap)
    FACE_LANDMARK_ASYMMETRY        106-pt landmarks: eye roll, nose/mouth/chin midline offset, contour mirror residual,
                                   IPD/face-width + eye-mouth ratio vs canonical priors AND vs the 2D reference
    FACE_IDENTITY_DRIFT            ArcFace w600k_r50 cosine, 2D ref face vs 3D front PBR face
    FACE_DINO_STRUCTURE_MISMATCH   DINOv2 ViT-B/14 patch cosine (mean/p10) + LPIPS(alex) on 5-pt aligned 224px crops
    FACE_NORMAL_RELIEF_CAMOUFLAGE  DSINE monocular normal prior of the aligned 2D ref vs the 3D normal AOV (same warp)
    HAND_ANATOMY_COLLAPSE          mediapipe HandLandmarker: detection, 21 keypoints, finger chain ratios, fused tips
  `--style stylized`: a FAIL backed by only ONE model family is downgraded to WARN (plan section 9) and escalates
  to the Tier-3 blind critic instead of hard-failing stylised art.

Outputs (--out-dir, default <roi-dir>):
    learned_optics_report.json     status PASS/WARN/FAIL, flags, warnings, every float, model versions, device, timings
    qa_learned_face_strip.png      un-shrunk 1536x512 [2D Ref + landmarks | 3D Glossy Matcap + symmetry | 3D PBR + scores]
Exit codes: 0 = PASS/WARN (or FAIL without --strict), 1 = FAIL with --strict, 2 = usage / environment error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------------------------
# Paths & model cache (must be set BEFORE importing torch / insightface / huggingface_hub)
# ---------------------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MODEL_ROOT = Path(os.environ.get("LEARNED_OPTICS_MODELS", str(REPO_ROOT / ".optics_models"))).resolve()
os.environ["INSIGHTFACE_HOME"] = str(MODEL_ROOT / "insightface")
os.environ["TORCH_HOME"] = str(MODEL_ROOT / "torch")
os.environ["HF_HOME"] = str(MODEL_ROOT / "hf")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
_dino_cache = MODEL_ROOT / "hf" / "hub" / "models--timm--vit_base_patch14_dinov2.lvd142m"
if _dino_cache.is_dir() and (
    any(p.is_file() for p in _dino_cache.glob("snapshots/*/*.safetensors"))
    or any(p.is_file() for p in _dino_cache.glob("snapshots/*/*.bin"))
):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights cached -> no network round-trip, fully reproducible
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

TOOL_VERSION = "1.0.0"
DEFAULT_THRESHOLDS = SCRIPT_DIR / "optics_thresholds.json"
DEFAULT_PORT = 8791
VIEWS = ("front", "l35", "r35", "p90")
FACE_PASSES = ("clay", "matcap", "pbr", "normal")
DET_PASSES = ("clay", "matcap", "pbr")  # `normal` is an encoded vector field, not a photo -> not detected
HAND_SIDES = ("l", "r")
HAND_PASSES = ("pbr", "clay")
FACE_RE = re.compile(r"^face_(front|l35|r35|p90)_(clay|matcap|pbr|normal)\.png$", re.I)
HAND_RE = re.compile(r"^hand_(l|r)_(clay|pbr)\.png$", re.I)
BG_BGR = (40, 40, 40)
ALIGN_SIZE = 224          # DINOv2 / LPIPS crop
NORMAL_SIZE = 448         # DSINE crop (multiple of 32)
ALIGN_SCALE = 0.78        # loosen the ArcFace 5-pt template so forehead + chin are inside the crop
DINO_MODEL = "vit_base_patch14_dinov2.lvd142m"
DSINE_HUB = "hugoycj/DSINE-hub"
HAND_TASK_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
POSE_TASK_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

# DSINE (hugoycj/DSINE-hub) output axes, verified empirically 2026-12-19 on (a) a synthetic Lambert sphere with
# known normals and (b) the repo's office samples (floor -> +Y, wall facing image-right -> -X):
#   DSINE = (+X image-LEFT, +Y UP, +Z toward camera)  ==  Blender camera (-x, +y, +z)
DSINE_FROM_BLENDER = (-1.0, 1.0, 1.0)

# ArcFace 112x112 5-pt template (insightface.utils.face_align.arcface_dst)
ARCFACE_DST = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]

# insightface 2d106det index map (verified visually on a frontal face, see report notes):
#   0 chin, 1..16 contour image-left (1 = eye height), 17..32 contour image-right (17 = eye height, k <-> k+16 mirror)
#   33..42 image-left eye (38 = pupil), 87..96 image-right eye (88 = pupil), 43..51 / 97..105 brows,
#   52..71 mouth (52 / 61 corners), 72..86 nose (86 tip, 80 subnasale)
L106 = {"chin": 0, "pupil_l": 38, "pupil_r": 88, "nose_tip": 86, "subnasale": 80, "mouth_l": 52, "mouth_r": 61,
        "width_l": 1, "width_r": 17}
CONTOUR_PAIRS = [(k, k + 16) for k in range(1, 17)]
HULL_IDX = list(range(0, 33)) + list(range(43, 52)) + list(range(97, 106))
FINGERS = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12], "ring": [13, 14, 15, 16],
           "pinky": [17, 18, 19, 20]}

FLAG_FAMILY = {
    "FACE_DETECTION_COLLAPSE": "insightface_scrfd",
    "FACE_LANDMARK_ASYMMETRY": "insightface_2d106",
    "FACE_IDENTITY_DRIFT": "arcface_w600k_r50",
    "FACE_DINO_STRUCTURE_MISMATCH": "dinov2_lpips",
    "FACE_NORMAL_RELIEF_CAMOUFLAGE": "dsine_normal_prior",
    "FACE_MULTIVIEW_NORMAL_COLLAPSE": "dsine_normal_prior",
    "HAND_ANATOMY_COLLAPSE": "mediapipe_hands",
    "BODY_POSE_ANATOMY_COLLAPSE": "mediapipe_pose",
    "BODY_STRUCTURE_MISMATCH": "dinov2_body",
}
BODY_FAMILIES = frozenset({"mediapipe_pose", "dinov2_body"})
HAND_FAMILIES = frozenset({"mediapipe_hands"})


def _log(msg: str) -> None:
    sys.stderr.write(f"[learned_optics] {msg}\n")
    sys.stderr.flush()


def _f(x, nd=4):
    """JSON-safe rounded float (None for NaN/inf/None)."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, nd)


def _sanitize_json(obj):
    """Recursively replace non-finite floats (NaN/Inf) and NumPy scalars with strict-JSON-safe values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item") and callable(obj.item) and getattr(obj, "ndim", 1) == 0:
        return _sanitize_json(obj.item())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------------------------
def load_thresholds(path: str | os.PathLike | None, style: str) -> dict:
    p = Path(path) if path else DEFAULT_THRESHOLDS
    data = json.loads(p.read_text(encoding="utf-8"))
    sec = data.get("learned_optics", data)
    if style not in sec:
        raise KeyError(f"thresholds file {p} has no learned_optics.{style} block")
    th = dict(sec[style])
    th["_source"] = str(p)
    th["_status"] = sec.get("_status", "")
    th["_provisional"] = "PROVISIONAL" in str(sec.get("_status", "")).upper()
    return th


# ---------------------------------------------------------------------------------------------
# Small geometry helpers (numpy only)
# ---------------------------------------------------------------------------------------------
def _np():
    import numpy as np  # noqa: WPS433
    return np


def _download_atomic(url: str, dst: Path) -> None:
    """Download `url` to `dst` atomically via a temporary `.part` file + `os.replace()`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + f".part.{os.getpid()}")
    try:
        urllib.request.urlretrieve(url, str(part))
        if not part.is_file() or part.stat().st_size == 0:
            raise OSError(f"downloaded file is empty: {url}")
        os.replace(str(part), str(dst))
    except BaseException:
        try:
            if part.exists():
                part.unlink()
        except OSError:
            pass
        raise


def _letterbox_square(bgr, size: int):
    """Pad image symmetrically to square over BG_BGR before resizing to (size, size) without aspect distortion."""
    import cv2
    h, w = bgr.shape[:2]
    side = max(h, w)
    if h != w:
        top = (side - h) // 2
        bottom = side - h - top
        left = (side - w) // 2
        right = side - w - left
        sq = cv2.copyMakeBorder(bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=BG_BGR)
    else:
        sq = bgr
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def umeyama_similarity(src, dst):
    """Least-squares 2D similarity (rotation+uniform scale+translation) src->dst; returns 2x3 matrix."""
    np = _np()
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if len(src) == 0 or len(dst) == 0:
        raise ValueError("empty keypoints in umeyama_similarity")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    var_s = float((s0 ** 2).sum() / len(src))
    if not math.isfinite(var_s) or var_s < 1e-12:
        raise ValueError("degenerate source keypoints (near-zero variance) in umeyama_similarity")
    scale = float((S * np.diag(D)).sum() / var_s)
    if not math.isfinite(scale) or scale <= 1e-6:
        raise ValueError("degenerate similarity scale")
    t = mu_d - scale * R @ mu_s
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


def align_template(size: int):
    np = _np()
    dst = np.array(ARCFACE_DST, np.float64)
    return (dst - 56.0) / 112.0 * size * ALIGN_SCALE + size / 2.0


def transform_pts(pts, M):
    np = _np()
    pts = np.asarray(pts, np.float64)
    return pts @ M[:, :2].T + M[:, 2]


def landmark_metrics(l106) -> dict:
    """Rotation/scale-invariant 2D face proportion metrics from insightface 106-pt landmarks."""
    np = _np()
    p = np.asarray(l106, np.float64)
    pl, pr = p[L106["pupil_l"]], p[L106["pupil_r"]]
    eye_vec = pr - pl
    ipd = float(np.linalg.norm(eye_vec))
    if ipd < 1e-6:
        return {"valid": False}
    ex = eye_vec / ipd                     # unit along eye line (image-left -> image-right)
    ey = np.array([-ex[1], ex[0]])         # perpendicular, pointing image-down for a level face
    mid = (pl + pr) / 2.0

    def lateral(q):  # signed offset from the pupil perpendicular bisector, in IPD units
        return float(np.dot(q - mid, ex) / ipd)

    def vertical(q):
        return float(np.dot(q - mid, ey) / ipd)

    mouth_c = (p[L106["mouth_l"]] + p[L106["mouth_r"]]) / 2.0
    width = float(abs(np.dot(p[L106["width_r"]] - p[L106["width_l"]], ex)))
    # mirror residual of bilateral contour pairs across the pupil midline (in the eye-aligned frame)
    loc = np.stack([(p - mid) @ ex, (p - mid) @ ey], 1) / ipd
    res = []
    for a, b in CONTOUR_PAIRS:
        ma = np.array([-loc[a, 0], loc[a, 1]])
        res.append(float(np.linalg.norm(ma - loc[b])))
    roll = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))
    # Eye aperture symmetry, pupil-in-socket gaze alignment & mouth tilt (catches cross-eyed / melted eye/mouth appeal defects)
    eye_l = loc[33:43]
    eye_r = loc[87:97]
    hl = float(eye_l[:, 1].max() - eye_l[:, 1].min())
    hr = float(eye_r[:, 1].max() - eye_r[:, 1].min())
    wl = float(eye_l[:, 0].max() - eye_l[:, 0].min())
    wr = float(eye_r[:, 0].max() - eye_r[:, 0].min())
    eye_ap_asym = abs(hl - hr) / max(hl, hr, 1e-6)
    pul = float((loc[L106["pupil_l"], 0] - eye_l[:, 0].min()) / max(wl, 1e-6))
    pur = float((loc[L106["pupil_r"], 0] - eye_r[:, 0].min()) / max(wr, 1e-6))
    eye_gaze_asym = abs(pul - pur)
    m_vec = loc[L106["mouth_r"]] - loc[L106["mouth_l"]]
    mouth_tilt = math.degrees(math.atan2(float(m_vec[1]), max(abs(float(m_vec[0])), 1e-6)))
    return {
        "valid": True,
        "ipd_px": _f(ipd, 2),
        "roll_deg": _f(roll, 3),
        "nose_offset_ipd": _f(lateral(p[L106["nose_tip"]])),
        "mouth_offset_ipd": _f(lateral(mouth_c)),
        "chin_offset_ipd": _f(lateral(p[L106["chin"]])),
        "contour_asym_ipd": _f(float(np.mean(res))),
        "contour_asym_max_ipd": _f(float(np.max(res))),
        "ipd_face_width": _f(ipd / width if width > 1e-6 else None),
        "eye_mouth_ratio": _f(vertical(mouth_c)),
        "eye_nose_ratio": _f(vertical(p[L106["nose_tip"]])),
        "eye_chin_ratio": _f(vertical(p[L106["chin"]])),
        "eye_aperture_asym": _f(eye_ap_asym),
        "eye_gaze_asym": _f(eye_gaze_asym),
        "mouth_tilt_deg": _f(mouth_tilt, 3),
    }


# ---------------------------------------------------------------------------------------------
# ROI discovery & image IO
# ---------------------------------------------------------------------------------------------
def discover_roi(roi_dir: Path) -> dict:
    found: dict = {"face": {}, "hand": {}, "manifest": None, "manifest_error": None}
    roi_root = roi_dir.resolve()
    cands: list[Path] = sorted(roi_dir.glob("*.png"))
    man = roi_dir / "roi_manifest.json"
    if man.is_file():
        try:
            data = json.loads(man.read_text(encoding="utf-8"))
            found["manifest"] = str(man)

            def walk(o):
                if isinstance(o, dict):
                    for v in o.values():
                        yield from walk(v)
                elif isinstance(o, (list, tuple)):
                    for v in o:
                        yield from walk(v)
                elif isinstance(o, str) and o.lower().endswith(".png"):
                    yield o

            for s in walk(data):
                q = Path(s)
                q = q if q.is_absolute() else (roi_dir / q)
                try:
                    qr = q.resolve()
                except OSError:
                    continue
                if not qr.is_relative_to(roi_root):
                    continue
                if qr.is_file():
                    cands.append(qr)
        except Exception as e:  # tolerant: fall back to glob only
            found["manifest_error"] = f"{type(e).__name__}: {e}"
    for q in cands:
        m = FACE_RE.match(q.name)
        if m:
            found["face"].setdefault(m.group(1).lower(), {}).setdefault(m.group(2).lower(), str(q.resolve()))
            continue
        m = HAND_RE.match(q.name)
        if m:
            found["hand"].setdefault(m.group(1).lower(), {}).setdefault(m.group(2).lower(), str(q.resolve()))
    return found


ROI_PAD = 0.5  # SCRFD under-scores faces that fill the frame (tight 512 ROI: 0.07 unpadded vs 0.91 padded)
ROI_PAD_RETRY_BELOW = 0.50  # retry detection on a padded canvas when the unpadded score is below this


def _imread_unicode(path: str | os.PathLike, flags: int | None = None):
    """Read an image from any Unicode / non-ASCII Windows path via np.fromfile + cv2.imdecode."""
    import cv2
    np = _np()
    if flags is None:
        flags = cv2.IMREAD_UNCHANGED
    p = Path(path)
    try:
        raw = np.fromfile(str(p), dtype=np.uint8)
    except OSError as e:
        raise OSError(f"cannot read {p}: {e}") from e
    if raw.size == 0:
        raise OSError(f"cannot read {p}: empty file")
    im = cv2.imdecode(raw, flags)
    if im is None:
        raise OSError(f"cannot decode image {p}")
    return im


def _imwrite_png_unicode(path: str | os.PathLike, img, compression: int = 1) -> None:
    """Write a PNG to any Unicode / non-ASCII Windows path via cv2.imencode + buf.tofile."""
    import cv2
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)])
    if not ok or buf is None or buf.size == 0:
        raise OSError(f"cv2.imencode('.png') failed for {p}")
    try:
        buf.tofile(str(p))
    except OSError as e:
        raise OSError(f"cannot write PNG {p}: {e}") from e
    if not p.is_file() or p.stat().st_size == 0:
        raise OSError(f"wrote empty PNG {p}")


def read_rgba(path: str, want_float: bool = False):
    """-> (bgr uint8 composited over BG, raw rgb float [0,1] (H,W,3) or None, alpha float [0,1] (H,W)).
    Integer compositing keeps a 512px tile at ~3 ms; the float RGB is only decoded for the normal AOV."""
    import cv2
    np = _np()
    im = _imread_unicode(path, cv2.IMREAD_UNCHANGED)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    scale = 65535.0 if im.dtype == np.uint16 else 255.0
    if im.shape[2] == 4:
        a = im[..., 3].astype(np.float32) / scale
    else:
        a = np.ones(im.shape[:2], np.float32)
    bgr = im[..., :3]
    bgr8 = (bgr >> 8).astype(np.uint8) if im.dtype == np.uint16 else bgr
    if im.shape[2] == 4:
        a8 = (a * 255.0 + 0.5).astype(np.uint16)[..., None]
        comp8 = ((bgr8.astype(np.uint16) * a8 + np.array(BG_BGR, np.uint16) * (255 - a8) + 127) // 255).astype(np.uint8)
    else:
        comp8 = np.ascontiguousarray(bgr8)
    rgb = (bgr[..., ::-1].astype(np.float32) / scale) if want_float else None
    return comp8, rgb, a


# ---------------------------------------------------------------------------------------------
# Model engine (kept warm by --serve)
# ---------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, device: str = "cuda"):
        t = time.perf_counter()
        self.lock = threading.Lock()
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="learned_optics")
        self.timings_load_ms: dict = {}
        self.ref_cache: dict = {}
        import numpy as np
        import torch
        self.np, self.torch = np, torch
        if device == "cuda" and not torch.cuda.is_available():
            _log("CUDA requested but torch.cuda.is_available() is False -> falling back to CPU")
            device = "cpu"
        self.device = device
        torch.manual_seed(0)
        np.random.seed(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        import onnxruntime as ort
        self.ort = ort
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            try:  # torch (cu130) is already imported, ORT reuses its CUDA 13 / cuDNN 9 DLLs
                ort.preload_dlls(directory="")
            except Exception as e:  # pragma: no cover
                _log(f"onnxruntime.preload_dlls failed: {e}")
        self._load_insightface()
        self._load_dino()
        self._load_lpips()
        self._load_dsine()
        self._load_hands()
        self.pose_landmarker = None
        self.timings_load_ms["total"] = _f((time.perf_counter() - t) * 1000, 1)

    # -- loaders -------------------------------------------------------------------------------
    def _load_insightface(self):
        t = time.perf_counter()
        import insightface
        from insightface.app import FaceAnalysis
        if self.device == "cuda":
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.face_app = FaceAnalysis(name="buffalo_l", root=os.environ["INSIGHTFACE_HOME"], providers=providers,
                                     allowed_modules=["detection", "landmark_2d_106", "landmark_3d_68", "recognition"])
        # det_thresh is deliberately tiny so weak/collapsed faces still report their (low) score.
        self.face_app.prepare(ctx_id=0 if self.device == "cuda" else -1, det_thresh=0.02, det_size=(640, 640))
        self.ort_providers = {}
        for k, m in self.face_app.models.items():
            sess = getattr(m, "session", None)
            if sess is None and hasattr(m, "session_for"):
                sess = None
            try:
                self.ort_providers[k] = sess.get_providers()[0] if sess is not None else "n/a"
            except Exception:
                self.ort_providers[k] = "n/a"
        self.insightface_version = getattr(insightface, "__version__", "?")
        self.timings_load_ms["insightface"] = _f((time.perf_counter() - t) * 1000, 1)

    def _load_dino(self):
        t = time.perf_counter()
        import timm
        torch = self.torch
        self.dino = timm.create_model(DINO_MODEL, pretrained=True, img_size=ALIGN_SIZE).eval().to(self.device)
        self.dino_prefix = int(getattr(self.dino, "num_prefix_tokens", 1))
        self.timm_version = timm.__version__
        self._imnet_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._imnet_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.timings_load_ms["dinov2"] = _f((time.perf_counter() - t) * 1000, 1)

    def _load_lpips(self):
        t = time.perf_counter()
        import lpips
        self.lpips = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval().to(self.device)
        self.lpips_version = getattr(lpips, "__version__", "0.1.4")
        self.timings_load_ms["lpips"] = _f((time.perf_counter() - t) * 1000, 1)

    def _load_dsine(self):
        """DSINE (Bae & Davison, CVPR 2024) via torch.hub repo hugoycj/DSINE-hub, built by hand so CPU also works."""
        t = time.perf_counter()
        torch = self.torch
        import importlib.util
        hub_dir = Path(torch.hub.get_dir())
        repo = hub_dir / "hugoycj_DSINE-hub_main"
        if not (repo / "hubconf.py").is_file():
            torch.hub.list(DSINE_HUB, trust_repo=True)  # downloads + extracts the repo zip into TORCH_HOME/hub
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        spec = importlib.util.spec_from_file_location("dsine_hubconf", str(repo / "hubconf.py"))
        hubconf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hubconf)
        from models import dsine as dsine_mod  # noqa: E402  (module lives in the hub repo)
        local = hub_dir / "checkpoints" / "dsine.pt"
        state = hubconf._load_state_dict(str(local) if local.is_file() else None)
        model = dsine_mod.DSINE()
        model.load_state_dict(state, strict=True)
        model.eval().to(self.device)
        model.pixel_coords = model.pixel_coords.to(self.device)
        self.dsine = model
        self._dsine_intrins = hubconf.get_intrins_from_fov
        self.timings_load_ms["dsine"] = _f((time.perf_counter() - t) * 1000, 1)

    def _load_hands(self):
        t = time.perf_counter()
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        task = MODEL_ROOT / "mediapipe" / "hand_landmarker.task"
        if not task.is_file():
            _log(f"downloading {HAND_TASK_URL}")
            _download_atomic(HAND_TASK_URL, task)
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=task.read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=0.1, min_hand_presence_confidence=0.1, min_tracking_confidence=0.1)
        self.mp = mp
        self.hands = vision.HandLandmarker.create_from_options(opts)
        self.mediapipe_version = mp.__version__
        self.timings_load_ms["mediapipe_hands"] = _f((time.perf_counter() - t) * 1000, 1)

    # -- info ----------------------------------------------------------------------------------
    def warmup(self):
        """Run every model once on synthetic input so the first real request is not paying CUDA/cuDNN init."""
        import cv2
        from insightface.app.common import Face
        np = self.np
        t = time.perf_counter()
        img = np.full((512, 512, 3), 128, np.uint8)
        cv2.circle(img, (256, 256), 120, (170, 170, 170), -1)
        self.detect(img)
        p = int(round(512 * ROI_PAD))
        self.detect(cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=BG_BGR))
        kps = (align_template(200) + 156).astype(np.float32)
        face = Face(bbox=np.array([156, 156, 356, 356], np.float32), kps=kps, det_score=np.float32(0.9))
        for task in ("landmark_2d_106", "landmark_3d_68", "recognition"):
            if task in self.face_app.models:
                self.face_app.models[task].get(img, face)
        self.dino_tokens(img[:ALIGN_SIZE, :ALIGN_SIZE])
        self.lpips_map(img[:ALIGN_SIZE, :ALIGN_SIZE], img[:ALIGN_SIZE, :ALIGN_SIZE])
        self.dsine_normal(np.ascontiguousarray(img[:NORMAL_SIZE, :NORMAL_SIZE]))
        self.hand(img)
        if (MODEL_ROOT / "mediapipe" / "pose_landmarker_lite.task").is_file():
            self.pose(img)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        self.timings_load_ms["warmup"] = _f((time.perf_counter() - t) * 1000, 1)

    # -- info ----------------------------------------------------------------------------------
    def info(self) -> dict:
        torch = self.torch
        return {
            "device": self.device,
            "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "onnxruntime": self.ort.__version__, "ort_providers": self.ort_providers,
            "models": {
                "face": f"insightface {self.insightface_version} buffalo_l (det_10g SCRFD, 2d106det, 1k3d68, w600k_r50 ArcFace)",
                "dino": f"timm {self.timm_version} {DINO_MODEL} @ {ALIGN_SIZE}px",
                "lpips": f"lpips {self.lpips_version} alex (spatial)",
                "normal_prior": f"DSINE ({DSINE_HUB}, dsine.pt) @ {NORMAL_SIZE}px, fov60 intrinsics",
                "hands": f"mediapipe {self.mediapipe_version} HandLandmarker float16 (Tasks API)",
                "pose": f"mediapipe {self.mediapipe_version} PoseLandmarker lite float16 (Tasks API)",
            },
            "load_ms": self.timings_load_ms,
        }

    # -- primitives ----------------------------------------------------------------------------
    def detect(self, bgr):
        """Best face (largest area x score, gated to score >= 0.30 when any passes) -> dict or None."""
        np = self.np
        bboxes, kpss = self.face_app.det_model.detect(bgr, input_size=(640, 640), max_num=0)
        if bboxes is None or len(bboxes) == 0:
            return None
        scores = bboxes[:, 4]
        area = np.maximum(0.0, bboxes[:, 2] - bboxes[:, 0]) * np.maximum(0.0, bboxes[:, 3] - bboxes[:, 1])
        high = np.where(scores >= 0.30)[0]
        cand = high if len(high) > 0 else np.arange(len(bboxes))
        i = int(cand[int(np.argmax(area[cand] * scores[cand]))])
        return {"bbox": bboxes[i, :4].astype(np.float64), "det_score": float(bboxes[i, 4]),
                "kps": None if kpss is None else kpss[i].astype(np.float64), "n_faces": int(len(bboxes))}

    def detect_roi(self, comp):
        """Detect on the ROI as-is; if weak, retry on a padded canvas (frame-filling faces) and keep the better.
        Returned coords are in the (possibly padded) detector frame; `pad` says which."""
        import cv2
        d = self.detect(comp)
        if d is not None:
            d["pad"] = 0
        if d is None or d["det_score"] < ROI_PAD_RETRY_BELOW:
            p = int(round(max(comp.shape[:2]) * ROI_PAD))
            imp = cv2.copyMakeBorder(comp, p, p, p, p, cv2.BORDER_CONSTANT, value=BG_BGR)
            d2 = self.detect(imp)
            if d2 is not None and (d is None or d2["det_score"] > d["det_score"]):
                d = dict(d2, pad=p, padded_image=imp)
        return d

    def analyze_roi(self, comp, det, want_embedding=True):
        """analyze() in the detector frame, then shift every coordinate back to ROI pixels."""
        pad = det.get("pad", 0)
        img = det.get("padded_image", comp) if pad else comp
        a = self.analyze(img, det=det, want_embedding=want_embedding)
        if a is None or not pad:
            return a
        a = dict(a)
        for k in ("bbox", "kps", "l106"):
            if a.get(k) is not None:
                a[k] = a[k] - pad
        if a.get("l68") is not None:
            a["l68"] = a["l68"].copy()
            a["l68"][:, :2] -= pad
        a.pop("padded_image", None)
        return a

    def analyze(self, bgr, det=None, want_embedding=True):
        """Detection + 106/68 landmarks + ArcFace embedding for the best face."""
        from insightface.app.common import Face
        np = self.np
        det = det or self.detect(bgr)
        if det is None or det["kps"] is None:
            return None
        face = Face(bbox=det["bbox"].astype(np.float32), kps=det["kps"].astype(np.float32),
                    det_score=np.float32(det["det_score"]))
        for task in ("landmark_2d_106", "landmark_3d_68"):
            if task in self.face_app.models:
                self.face_app.models[task].get(bgr, face)
        out = dict(det)
        out["l106"] = np.asarray(face.landmark_2d_106, np.float64) if face.get("landmark_2d_106") is not None else None
        out["l68"] = np.asarray(face.landmark_3d_68, np.float64) if face.get("landmark_3d_68") is not None else None
        pose = face.get("pose")
        out["pose_pitch_yaw_roll"] = [_f(v, 3) for v in pose] if pose is not None else None
        if want_embedding and "recognition" in self.face_app.models:
            emb = self.face_app.models["recognition"].get(bgr, face)
            emb = np.asarray(emb, np.float64).ravel()
            out["emb_norm"] = float(np.linalg.norm(emb))  # raw ArcFace feature norm ~ recognisability / quality proxy
            out["emb"] = emb / (out["emb_norm"] + 1e-12)
        return out

    def aligned(self, img, kps, size, flags=None):
        import cv2
        M = umeyama_similarity(kps, align_template(size))
        interp = cv2.INTER_LINEAR if flags is None else flags
        return cv2.warpAffine(img, M, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=BG_BGR if img.ndim == 3 and img.shape[2] == 3 and img.dtype == self.np.uint8 else 0), M

    def hull_mask(self, l106, M, size):
        import cv2
        np = self.np
        pts = transform_pts(np.asarray(l106)[HULL_IDX], M).astype(np.int32)
        m = np.zeros((size, size), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
        return m.astype(bool)

    def dino_tokens(self, bgr224):
        torch = self.torch
        x = torch.from_numpy(bgr224[..., ::-1].copy()).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = (x - self._imnet_mean) / self._imnet_std
        with torch.inference_mode():
            f = self.dino.forward_features(x)[0, self.dino_prefix:]
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        return f  # (256, 768)

    def lpips_map(self, a224, b224):
        torch = self.torch

        def t(im):
            return (torch.from_numpy(im[..., ::-1].copy()).to(self.device).permute(2, 0, 1)[None].float() / 127.5 - 1.0)

        with torch.inference_mode():
            m = self.lpips(t(a224), t(b224))
        return m[0, 0].float().cpu().numpy()

    def dsine_normal(self, rgb_u8):
        """-> (H,W,3) float32 normals in DSINE axes (+X image-left, +Y up, +Z toward camera)."""
        torch = self.torch
        F = torch.nn.functional
        H, W = rgb_u8.shape[:2]
        x = torch.from_numpy(rgb_u8.astype(self.np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        x = (x - self._imnet_mean) / self._imnet_std
        intr = self._dsine_intrins(new_fov=60.0, H=H, W=W, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            n = self.dsine(x, intrins=intr)[-1]
        n = F.normalize(n.float(), dim=1)
        return n[0].permute(1, 2, 0).cpu().numpy()

    def _ensure_pose(self):
        """Lazy-load MediaPipe PoseLandmarker (33 full-body keypoints) when --fullbody-pbr or --selftest runs."""
        if self.pose_landmarker is not None:
            return self.pose_landmarker
        t = time.perf_counter()
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        task = MODEL_ROOT / "mediapipe" / "pose_landmarker_lite.task"
        if not task.is_file():
            _log(f"downloading {POSE_TASK_URL}")
            _download_atomic(POSE_TASK_URL, task)
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=task.read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2, min_tracking_confidence=0.2)
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.timings_load_ms["mediapipe_pose"] = _f((time.perf_counter() - t) * 1000, 1)
        return self.pose_landmarker

    def pose(self, bgr):
        np = self.np
        landmarker = self._ensure_pose()
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        res = landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not res.pose_landmarks:
            return None
        lm = np.array([[p.x, p.y, p.z, getattr(p, "visibility", 1.0)] for p in res.pose_landmarks[0]], np.float64)
        return {"lm": lm}

    def hand(self, bgr):
        np = self.np
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        res = self.hands.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_landmarks:
            return None
        lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float64)
        wl = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]], np.float64) if res.hand_world_landmarks else None
        cat = res.handedness[0][0] if res.handedness and res.handedness[0] else None
        return {"lm": lm, "world": wl, "score": float(cat.score) if cat is not None else None,
                "handedness": getattr(cat, "category_name", None) if cat is not None else None}

    # -- reference face (cached by path + mtime) ----------------------------------------------
    def reference(self, ref_path: str) -> dict:
        import cv2
        np = self.np
        st = os.stat(ref_path)
        key = (os.path.abspath(ref_path), st.st_mtime_ns, st.st_size)
        if key in self.ref_cache:
            r = dict(self.ref_cache[key])
            r["cached"] = True
            return r
        img = read_rgba(ref_path)[0]
        H, W = img.shape[:2]
        # Attempt 1: full frame. Attempt 2: padded full frame (downscaled to <=1024px first if larger) for
        # frame-filling portraits. Attempt 3+: head-region crops for full-body concepts.
        attempts = [("full", img, (0, 0))]
        if max(H, W) <= 1024:
            pad_src = img
        else:
            sc = 1024.0 / float(max(H, W))
            pad_src = cv2.resize(img, (max(1, int(round(W * sc))), max(1, int(round(H * sc)))), interpolation=cv2.INTER_AREA)
        p = int(0.5 * max(pad_src.shape[:2]))
        attempts.append(("full_padded", cv2.copyMakeBorder(pad_src, p, p, p, p, cv2.BORDER_CONSTANT, value=BG_BGR), (-p, -p)))
        for name, (y0, y1, x0, x1) in (("top40_center60", (0.0, 0.40, 0.20, 0.80)), ("top25_center40", (0.0, 0.25, 0.30, 0.70))):
            ys, ye, xs, xe = int(y0 * H), int(y1 * H), int(x0 * W), int(x1 * W)
            if ye - ys > 32 and xe - xs > 32:
                attempts.append((name, img[ys:ye, xs:xe].copy(), (xs, ys)))
        best = None
        tried = []
        for name, im, off in attempts:
            d = self.detect(im)
            tried.append({"crop": name, "det_score": _f(d["det_score"]) if d else None})
            if d is not None and (best is None or d["det_score"] > best[1]["det_score"] + 1e-6):
                best = (name, d, im, off)
        out = {"path": ref_path, "size": [W, H], "attempts": tried, "cached": False}
        if best is None:
            out["face"] = None
        else:
            name, d, im, off = best
            fa = self.analyze(im, det=d)
            out.update({"crop": name, "crop_offset": list(off), "face": fa, "image": im})
            if fa is not None and fa.get("kps") is not None and fa.get("l106") is not None:
                try:
                    a224, M224 = self.aligned(im, fa["kps"], ALIGN_SIZE)
                    a448, M448 = self.aligned(im, fa["kps"], NORMAL_SIZE)
                except ValueError:
                    a224 = a448 = None
                if a224 is not None:
                    out["aligned224"] = a224
                    out["M224"] = M224
                    out["hull224"] = self.hull_mask(fa["l106"], M224, ALIGN_SIZE)
                    out["hull448"] = self.hull_mask(fa["l106"], M448, NORMAL_SIZE)
                    out["normal448"] = self.dsine_normal(np.ascontiguousarray(a448[..., ::-1]))
                    out["aligned448"] = a448
        if len(self.ref_cache) > 16:
            self.ref_cache.clear()
        self.ref_cache[key] = out
        return out


# ---------------------------------------------------------------------------------------------
# Character lens
# ---------------------------------------------------------------------------------------------
class Judge:
    def __init__(self, th: dict, style: str):
        self.th, self.style = th, style
        self.items: list[dict] = []

    def add(self, flag: str, severity: str, reason: str, family: str | None = None, **metrics):
        self.items.append({"flag": flag, "severity": severity, "family": family or FLAG_FAMILY.get(flag, "info"),
                           "reason": reason, "metrics": metrics, "downgraded": False})

    def lo(self, flag, name, value, warn_key=None, fail_key=None, label=None):
        """value below threshold is bad."""
        label = label or name
        if value is None:
            return
        try:
            fv = float(value)
        except (TypeError, ValueError):
            return
        if not math.isfinite(fv):
            return
        fk, wk = fail_key or f"{name}_fail", warn_key or f"{name}_warn"
        if fk in self.th and fv < self.th[fk]:
            self.add(flag, "FAIL", f"{label}={fv:.3f} < fail {self.th[fk]}", **{name: _f(fv)})
        elif wk in self.th and fv < self.th[wk]:
            self.add(flag, "WARN", f"{label}={fv:.3f} < warn {self.th[wk]}", **{name: _f(fv)})

    def hi(self, flag, name, value, warn_key=None, fail_key=None, label=None, absval=False):
        """value above threshold is bad."""
        label = label or name
        if value is None:
            return
        try:
            fv = float(value)
        except (TypeError, ValueError):
            return
        if not math.isfinite(fv):
            return
        v = abs(fv) if absval else fv
        fk, wk = fail_key or f"{name}_fail", warn_key or f"{name}_warn"
        if fk in self.th and v > self.th[fk]:
            self.add(flag, "FAIL", f"|{label}|={v:.3f} > fail {self.th[fk]}", **{name: _f(fv)})
        elif wk in self.th and v > self.th[wk]:
            self.add(flag, "WARN", f"|{label}|={v:.3f} > warn {self.th[wk]}", **{name: _f(fv)})

    def finalize(self) -> tuple[str, list, list, dict]:
        if self.style == "stylized":
            fam_fail = {i["family"] for i in self.items if i["severity"] == "FAIL" and i["family"] != "info"}
            body_fams = fam_fail & BODY_FAMILIES
            hand_fams = fam_fail & HAND_FAMILIES
            face_fams = fam_fail - BODY_FAMILIES - HAND_FAMILIES
            for i in self.items:
                if i["severity"] != "FAIL":
                    continue
                fam = i["family"]
                if fam in BODY_FAMILIES:
                    single = len(body_fams) < 2
                elif fam in HAND_FAMILIES:
                    single = len(hand_fams) < 2
                elif fam == "info":
                    single = False
                else:
                    single = len(face_fams) < 2
                if single:
                    i["severity"] = "WARN"
                    i["downgraded"] = True
                    i["reason"] += " [stylized: single-model miss downgraded to WARN -> escalate to Tier-3 blind critic]"
        flags, warns, details = [], [], {}
        rank = {"INFO": 0, "WARN": 1, "FAIL": 2}
        for i in self.items:
            d = details.setdefault(i["flag"], {"severity": "INFO", "family": i["family"], "reasons": [], "downgraded": False})
            d["reasons"].append(f"[{i['severity']}] {i['reason']}")
            d["downgraded"] = d["downgraded"] or i["downgraded"]
            if rank[i["severity"]] > rank[d["severity"]]:
                d["severity"] = i["severity"]
        for k, d in details.items():
            if d["severity"] == "FAIL":
                flags.append(k)
            elif d["severity"] == "WARN":
                warns.append(k)
        status = "FAIL" if flags else ("WARN" if warns else "PASS")
        return status, sorted(flags), sorted(warns), details


def _is_fullbody_reference(eng: Engine, ref_full, R: dict | None = None) -> tuple[bool, str]:
    """Verify ref_full depicts a full body rather than a vertical portrait headshot:
    requires detected face bbox height < 0.28 * image height AND MediaPipe Pose detecting hips + legs."""
    H_r, W_r = ref_full.shape[:2]
    ref_det = eng.detect(ref_full)
    face_h_frac = None
    if ref_det is not None and ref_det.get("bbox") is not None:
        b = ref_det["bbox"]
        face_h_frac = float(b[3] - b[1]) / max(float(H_r), 1.0)
    elif R is not None and R.get("face") is not None and R["face"].get("bbox") is not None:
        crop_name = R.get("crop")
        b = R["face"]["bbox"]
        if crop_name in ("full", "top40_center60", "top25_center40"):
            face_h_frac = float(b[3] - b[1]) / max(float(H_r), 1.0)
        elif crop_name == "full_padded":
            sc = 1.0 if max(H_r, W_r) <= 1024 else (1024.0 / float(max(H_r, W_r)))
            face_h_frac = float(b[3] - b[1]) / max(float(H_r) * sc, 1.0)
    if face_h_frac is None:
        return False, "no face detected in --ref-face to verify full-body framing"
    if face_h_frac >= 0.28:
        return False, f"--ref-face is a portrait/bust crop (face height {face_h_frac:.2f} >= 0.28 of image height)"
    ref_pose = eng.pose(ref_full)
    if ref_pose is None:
        return False, "MediaPipe Pose did not detect a body in --ref-face"
    rlm = ref_pose["lm"]

    def _rvis(idx: int) -> bool:
        x, y, _, v = rlm[idx]
        return bool(v >= 0.45 and -0.02 <= x <= 1.02 and -0.02 <= y <= 1.02)

    hips_vis = _rvis(23) and _rvis(24)
    legs_vis = (_rvis(25) and _rvis(26)) or (_rvis(27) and _rvis(28))
    if not (hips_vis and legs_vis):
        return False, "hips/legs not visible in --ref-face (portrait/upper-body crop)"
    return True, "verified_fullbody"


def run_character(eng: Engine, roi_dir: str, ref_face: str | None = None, style: str = "realistic",
                  out_dir: str | None = None, thresholds: str | None = None, strict: bool = False,
                  debug: bool = False, fullbody_pbr: str | None = None,
                  ref_fullbody: str | None = None) -> tuple[dict, int]:
    import cv2
    np = eng.np
    with eng.lock:
        t0 = time.perf_counter()
        tm: dict = {}

        def lap(name, t):
            tm[name] = _f((time.perf_counter() - t) * 1000, 1)
            return time.perf_counter()

        roi = Path(roi_dir).resolve()
        out = Path(out_dir).resolve() if out_dir else roi
        out.mkdir(parents=True, exist_ok=True)
        th = load_thresholds(thresholds, style)
        J = Judge(th, style)
        skipped: dict = {}
        rep: dict = {
            "tool": "learned_optics", "lens": "character", "version": TOOL_VERSION, "style": style, "strict": strict,
            "inputs": {"roi_dir": str(roi), "ref_face": ref_face, "ref_fullbody": ref_fullbody,
                       "fullbody_pbr": fullbody_pbr, "out_dir": str(out)},
        }
        t = time.perf_counter()
        found = discover_roi(roi)
        rep["inputs"].update({"manifest": found["manifest"], "manifest_error": found["manifest_error"],
                              "face_files": found["face"], "hand_files": found["hand"]})
        # hands run on mediapipe (CPU, ctypes releases the GIL) concurrently with the GPU face lenses
        hand_future = eng.pool.submit(hands_job, eng, found["hand"], th)
        hand_done = False
        try:
            imgs: dict = {}
            jobs = [((view, ps), path) for view, passes in found["face"].items() for ps, path in passes.items()]

            def _read(job):
                (view, ps), path = job
                try:
                    return job[0], read_rgba(path, want_float=(ps == "normal")), None
                except Exception as e:  # noqa: BLE001
                    return job[0], None, str(e)

            for key, val, err in eng.pool.map(_read, jobs):
                if err:
                    skipped[f"read:face_{key[0]}_{key[1]}"] = err
                else:
                    imgs[key] = val
            t = lap("io_ms", t)

            # ---- 1. detection per view & pass ------------------------------------------------------
            detection: dict = {}
            dets: dict = {}
            det_keys = [(view, ps) for view in VIEWS for ps in DET_PASSES if (view, ps) in imgs]
            for key, d in zip(det_keys, eng.pool.map(lambda k: eng.detect_roi(imgs[k][0]), det_keys)):
                dets[key] = d
            for view in VIEWS:
                for ps in DET_PASSES:
                    if (view, ps) not in imgs:
                        continue
                    d = dets[(view, ps)]
                    detection.setdefault(view, {})[ps] = (
                        {"detected": False, "det_score": 0.0} if d is None else
                        {"detected": True, "det_score": _f(d["det_score"]), "bbox": [_f(v - d["pad"], 1) for v in d["bbox"]],
                         "n_faces": d["n_faces"], "padded_retry": bool(d["pad"])})
                if (view, "normal") in imgs:
                    detection.setdefault(view, {})["normal"] = {"skipped": "normal AOV is an encoded vector field (not detected)"}
            rep["detection"] = detection
            t = lap("detect_ms", t)

            fp, fm = ("front", "pbr"), ("front", "matcap")
            primary_key = next((k for k in (fp, fm, ("front", "clay")) if k in imgs), None)
            if primary_key is None:
                skipped["face"] = "no face_front_{pbr|matcap|clay}.png in roi-dir"
                J.add("NO_FACE_ROI_INPUTS", "WARN", "no front face ROI renders found - face lenses skipped")
            else:
                s_p = dets.get(fp)["det_score"] if dets.get(fp) else (0.0 if fp in imgs else None)
                s_m = dets.get(fm)["det_score"] if dets.get(fm) else (0.0 if fm in imgs else None)
                if s_p is None and s_m is None:  # only clay available
                    s_c = dets.get(("front", "clay"))
                    s_c = s_c["det_score"] if s_c else 0.0
                    J.lo("FACE_DETECTION_COLLAPSE", "det_score", s_c, label="front_clay det_score")
                else:
                    scores = [s for s in (s_p, s_m) if s is not None]
                    worst, best = min(scores), max(scores)
                    if best < th["det_score_fail"]:
                        J.add("FACE_DETECTION_COLLAPSE", "FAIL",
                              f"front det_score pbr={s_p} matcap={s_m} all < fail {th['det_score_fail']}",
                              front_pbr=_f(s_p), front_matcap=_f(s_m))
                    elif worst < th["det_score_fail"] or worst < th["det_score_warn"]:
                        J.add("FACE_DETECTION_COLLAPSE", "WARN",
                              f"front det_score pbr={_f(s_p)} matcap={_f(s_m)} (one pass below fail/warn)",
                              front_pbr=_f(s_p), front_matcap=_f(s_m))
                # side views: informational warnings only (profile 90 legitimately scores low)
                for v in ("l35", "r35"):
                    for ps in ("pbr", "matcap"):
                        d = detection.get(v, {}).get(ps)
                        if d and d.get("det_score", 1.0) < th["det_score_fail"]:
                            J.add("FACE_DETECTION_COLLAPSE", "INFO", f"{v}/{ps} det_score={d.get('det_score')} (3/4 view, informational)")

            # ---- 2. landmarks on 3D front + ref ----------------------------------------------------
            A3 = None
            if primary_key is not None and dets.get(primary_key) is not None:
                A3 = eng.analyze_roi(imgs[primary_key][0], dets[primary_key])
            Am = None
            if fm in imgs and fm != primary_key and dets.get(fm) is not None:
                Am = eng.analyze_roi(imgs[fm][0], dets[fm], want_embedding=False)
            t = lap("landmarks3d_ms", t)
            R = None
            if ref_face:
                if not os.path.isfile(ref_face):
                    skipped["ref_face"] = f"reference not found: {ref_face}"
                    J.add("REF_FACE_NOT_FOUND", "WARN", skipped["ref_face"])
                else:
                    try:
                        R = eng.reference(ref_face)
                    except OSError as e:
                        skipped["ref_face"] = f"cannot read reference {ref_face}: {e}"
                        J.add("REF_FACE_NOT_FOUND", "WARN", skipped["ref_face"])
                        R = None
                    if R is not None and (R.get("face") is None or R["face"].get("l106") is None):
                        skipped["ref_face"] = ("no face detected in the 2D reference (faceless mannequin / dress-form concept?) "
                                               f"attempts={R.get('attempts')}")
                        J.add("REF_FACE_NOT_FOUND", "WARN", skipped["ref_face"])
                        R = dict(R, face=None)
            else:
                skipped["ref_face"] = "no --ref-face given (identity / DINO / normal-prior lenses need a 2D reference)"
            t = lap("reference_ms", t)

            lm_rep: dict = {"source_3d": "_".join(primary_key) if primary_key else None}
            if A3 is not None and A3.get("l106") is not None:
                m3 = landmark_metrics(A3["l106"])
                lm_rep["3d_front"] = m3
                lm_rep["3d_front_arcface_feat_norm"] = _f(A3.get("emb_norm"), 3)
                if A3.get("emb_norm") is not None and A3["emb_norm"] < th.get("arcface_feat_norm_warn", 0):
                    J.add("FACE_DETECTION_COLLAPSE", "WARN", f"3D front ArcFace feature norm {A3['emb_norm']:.2f} < warn "
                          f"{th['arcface_feat_norm_warn']} (low recognisability: featureless / melted face)",
                          family="arcface_w600k_r50", arcface_feat_norm=_f(A3["emb_norm"], 3))
                lm_rep["3d_front_pose_pitch_yaw_roll"] = A3.get("pose_pitch_yaw_roll")
                if Am is not None and Am.get("l106") is not None:
                    lm_rep["3d_front_matcap"] = landmark_metrics(Am["l106"])
                if m3.get("valid"):
                    F = "FACE_LANDMARK_ASYMMETRY"
                    J.hi(F, "roll_deg", m3["roll_deg"], absval=True)
                    J.hi(F, "nose_offset_ipd", m3["nose_offset_ipd"], absval=True)
                    J.hi(F, "mouth_offset_ipd", m3["mouth_offset_ipd"], absval=True)
                    J.hi(F, "chin_offset_ipd", m3["chin_offset_ipd"], absval=True)
                    J.hi(F, "contour_asym_ipd", m3["contour_asym_ipd"])
                    J.hi(F, "eye_aperture_asym", m3.get("eye_aperture_asym"))
                    J.hi(F, "eye_gaze_asym", m3.get("eye_gaze_asym"))
                    J.hi(F, "mouth_tilt_deg", m3.get("mouth_tilt_deg"), absval=True)
                    for key in ("ipd_face_width", "eye_mouth_ratio"):
                        lo_, hi_ = th[f"{key}_range"]
                        v = m3.get(key)
                        if v is not None and not (lo_ <= v <= hi_):
                            J.add(F, "WARN", f"{key}={v:.3f} outside canonical prior [{lo_}, {hi_}]", **{key: v})
                if R is not None and R.get("face") is not None:
                    mr = landmark_metrics(R["face"]["l106"])
                    lm_rep["ref"] = mr
                    lm_rep["ref_arcface_feat_norm"] = _f(R["face"].get("emb_norm"), 3)
                    if R["face"].get("emb_norm") is not None and R["face"]["emb_norm"] < th.get("ref_feat_norm_warn", 0):
                        J.add("REF_FACE_LOW_QUALITY", "WARN", f"2D reference ArcFace feature norm {R['face']['emb_norm']:.2f} < "
                              f"{th['ref_feat_norm_warn']}: reference face is weak/faceless (mannequin?) - ref-based lenses unreliable")
                    lm_rep["ref_pose_pitch_yaw_roll"] = R["face"].get("pose_pitch_yaw_roll")
                    if mr.get("valid") and m3.get("valid"):
                        deltas = {}
                        for key in ("ipd_face_width", "eye_mouth_ratio", "eye_nose_ratio", "eye_chin_ratio"):
                            a, b = m3.get(key), mr.get(key)
                            if a is not None and b:
                                deltas[f"{key}_rel_delta"] = _f(abs(a - b) / abs(b))
                        lm_rep["delta_vs_ref"] = deltas
                        for key in ("ipd_face_width_rel_delta", "eye_mouth_ratio_rel_delta"):
                            v = deltas.get(key)
                            if v is None:
                                continue
                            if v > th["ref_rel_delta_fail"]:
                                J.add("FACE_LANDMARK_ASYMMETRY", "FAIL", f"{key}={v:.3f} > fail {th['ref_rel_delta_fail']} (3D vs 2D ref)", **{key: v})
                            elif v > th["ref_rel_delta_warn"]:
                                J.add("FACE_LANDMARK_ASYMMETRY", "WARN", f"{key}={v:.3f} > warn {th['ref_rel_delta_warn']} (3D vs 2D ref)", **{key: v})
            else:
                skipped["landmarks"] = "no face detected on the 3D front ROI" if primary_key else "no front ROI"
            rep["landmarks"] = lm_rep

            # ---- 3. identity -------------------------------------------------------------------------
            ident: dict = {}
            if A3 is not None and R is not None and R.get("face") is not None and "emb" in A3 and "emb" in R["face"]:
                cos = float(np.dot(A3["emb"], R["face"]["emb"]))
                ident = {"arcface_cosine": _f(cos), "ref_det_score": _f(R["face"]["det_score"]),
                         "ref_crop": R.get("crop"), "ref_cached": R.get("cached")}
                J.lo("FACE_IDENTITY_DRIFT", "identity_cos", ident["arcface_cosine"], label="arcface_cosine")
            else:
                skipped["identity"] = skipped.get("ref_face") or skipped.get("landmarks") or "missing face embedding"
            rep["identity"] = ident
            t = lap("identity_ms", t)

            # ---- 4. DINOv2 + LPIPS structure ----------------------------------------------------------
            struct: dict = {}
            crops3 = None
            if (
                A3 is not None
                and A3.get("l106") is not None
                and A3.get("kps") is not None
                and R is not None
                and R.get("face") is not None
                and "aligned224" in R
                and "hull224" in R
            ):
                try:
                    a3, M3 = eng.aligned(imgs[primary_key][0], A3["kps"], ALIGN_SIZE)
                except ValueError as e:
                    skipped["structure"] = str(e)
                    a3 = None
                if a3 is not None:
                    hull3 = eng.hull_mask(A3["l106"], M3, ALIGN_SIZE)
                    union = hull3 | R["hull224"]
                    union_d = cv2.dilate(union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                    gray = np.full_like(a3, 128)
                    ref_m = np.where(union_d[..., None], R["aligned224"], gray)
                    a3_m = np.where(union_d[..., None], a3, gray)
                    f_ref, f_3d = eng.dino_tokens(ref_m), eng.dino_tokens(a3_m)
                    cos_p = (f_ref * f_3d).sum(-1).cpu().numpy()
                    g = int(round(math.sqrt(cos_p.shape[0])))
                    cov = cv2.resize(union.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA).ravel()
                    sel = cos_p[cov >= 0.5] if (cov >= 0.5).sum() >= 8 else cos_p
                    lp = eng.lpips_map(ref_m, a3_m)
                    lp_face = float(lp[union].mean()) if union.any() else float(lp.mean())
                    struct = {"dino_patch_cos_mean": _f(sel.mean()), "dino_patch_cos_p10": _f(np.percentile(sel, 10)),
                              "dino_patch_cos_mean_all": _f(cos_p.mean()), "dino_face_patches": int(sel.size),
                              "lpips_alex": _f(lp_face), "lpips_alex_full": _f(lp.mean()), "crop_px": ALIGN_SIZE}
                    crops3 = (a3, M3, ref_m, a3_m)
                    J.lo("FACE_DINO_STRUCTURE_MISMATCH", "dino_patch_cos_mean", struct["dino_patch_cos_mean"])
                    J.lo("FACE_DINO_STRUCTURE_MISMATCH", "dino_patch_cos_p10", struct["dino_patch_cos_p10"])
                    J.hi("FACE_DINO_STRUCTURE_MISMATCH", "lpips", struct["lpips_alex"], label="lpips_alex")
            else:
                skipped["structure"] = skipped.get("ref_face") or skipped.get("landmarks") or "missing aligned crops"
            rep["structure"] = struct
            t = lap("structure_ms", t)

            # ---- 5. normal-relief camouflage --------------------------------------------------------
            nrep: dict = {}
            fn = ("front", "normal")
            dbg_normals = None
            if fn not in imgs:
                skipped["normal_relief"] = "face_front_normal.png missing"
            elif (
                A3 is None
                or A3.get("l106") is None
                or A3.get("kps") is None
                or R is None
                or R.get("face") is None
                or "normal448" not in R
                or "hull448" not in R
            ):
                skipped["normal_relief"] = skipped.get("ref_face") or skipped.get("landmarks") or "missing reference normal prior"
            else:
                _, nrgb, nalpha = imgs[fn]
                n_bl = nrgb.astype(np.float32) * 2.0 - 1.0
                try:
                    M = umeyama_similarity(A3["kps"], align_template(NORMAL_SIZE))
                except ValueError as e:
                    skipped["normal_relief"] = str(e)
                    M = None
                det_m = float(np.linalg.det(M[:, :2])) if M is not None else 0.0
                if M is not None and (not math.isfinite(det_m) or abs(det_m) < 1e-12):
                    skipped["normal_relief"] = "degenerate similarity warp (near-zero determinant)"
                    M = None
                if M is not None:
                    warped = cv2.warpAffine(np.dstack([n_bl, nalpha]).astype(np.float32), M, (NORMAL_SIZE, NORMAL_SIZE),
                                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    nw, aw = warped[..., :3], warped[..., 3]
                    # rotate vectors by the in-plane rotation of the similarity warp (image coords: +x right, +y down)
                    Rm = M[:, :2] / math.sqrt(abs(det_m))
                    vx, vy = nw[..., 0], -nw[..., 1]
                    rx = Rm[0, 0] * vx + Rm[0, 1] * vy
                    ry = Rm[1, 0] * vx + Rm[1, 1] * vy
                    n3 = np.dstack([rx, -ry, nw[..., 2]]) * np.array(DSINE_FROM_BLENDER, np.float32)
                    n3 /= np.linalg.norm(n3, axis=-1, keepdims=True) + 1e-8
                    hull3 = eng.hull_mask(A3["l106"], M, NORMAL_SIZE)
                    mask = hull3 & R["hull448"] & (aw > 0.5)
                    mask = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                    npri = R["normal448"]
                    if mask.sum() < 200:
                        skipped["normal_relief"] = f"face mask too small ({int(mask.sum())} px) after alignment"
                    else:
                        dots = np.clip((n3 * npri).sum(-1), -1, 1)
                        ang = np.degrees(np.arccos(dots))[mask]
                        # "relief" = spread of normals over the face; flat AI faces have low 3D relief vs the prior
                        rel3 = float(np.degrees(np.arccos(np.clip(n3[mask][:, 2], -1, 1))).mean())
                        relp = float(np.degrees(np.arccos(np.clip(npri[mask][:, 2], -1, 1))).mean())
                        nrep = {"mean_deg": _f(ang.mean(), 3), "median_deg": _f(np.median(ang), 3), "p90_deg": _f(np.percentile(ang, 90), 3),
                                "mask_px": int(mask.sum()), "relief_3d_mean_tilt_deg": _f(rel3, 3), "relief_prior_mean_tilt_deg": _f(relp, 3),
                                "model": "DSINE", "convention_note": "3D Blender camera normals converted to DSINE axes (-x,+y,+z)"}
                        J.hi("FACE_NORMAL_RELIEF_CAMOUFLAGE", "normal_mean_deg", nrep["mean_deg"], label="normal mean_deg")
                        rr = rel3 / relp if relp > 1e-6 else None
                        nrep["relief_ratio_3d_vs_prior"] = _f(rr)
                        J.lo("FACE_NORMAL_RELIEF_CAMOUFLAGE", "normal_relief_ratio", nrep["relief_ratio_3d_vs_prior"],
                             label="relief_ratio (3D tilt / prior tilt; flat geometry -> 0)")
                        if "normal_p90_deg_warn" in th:
                            J.hi("FACE_NORMAL_RELIEF_CAMOUFLAGE", "normal_p90_deg", nrep["p90_deg"], label="normal p90_deg")
                        elif nrep["p90_deg"] is not None and nrep["p90_deg"] > th["normal_p90_deg_fail"]:
                            J.add("FACE_NORMAL_RELIEF_CAMOUFLAGE", "FAIL", f"normal p90_deg={nrep['p90_deg']:.1f} > fail {th['normal_p90_deg_fail']}",
                                  p90_deg=nrep["p90_deg"])
                        dbg_normals = (npri, n3, mask)
            rep["normal_relief"] = nrep

            # ---- 5b. multi-view DSINE self-consistency (l35/r35) & profile (p90) depth sanity --------
            # Catches "front-only billboard faces" that look OK head-on but flatten or shear at 35 deg / 90 deg.
            mv_rep: dict = {}
            for view in ("l35", "r35"):
                vp, vn = (view, "pbr"), (view, "normal")
                if vp not in imgs or vn not in imgs:
                    continue
                pbr_bgr, _, pbr_alpha = imgs[vp]
                _, nrgb, nalpha = imgs[vn]
                pbr_rgb_448 = cv2.resize(pbr_bgr[..., ::-1], (NORMAL_SIZE, NORMAL_SIZE), interpolation=cv2.INTER_AREA)
                n_bl = cv2.resize(nrgb.astype(np.float32) * 2.0 - 1.0, (NORMAL_SIZE, NORMAL_SIZE), interpolation=cv2.INTER_LINEAR)
                pbr_al_448 = cv2.resize(pbr_alpha.astype(np.float32), (NORMAL_SIZE, NORMAL_SIZE), interpolation=cv2.INTER_LINEAR)
                n_al_448 = cv2.resize(nalpha.astype(np.float32), (NORMAL_SIZE, NORMAL_SIZE), interpolation=cv2.INTER_LINEAR)
                al_448 = np.minimum(pbr_al_448, n_al_448)
                n3_mv = n_bl * np.array(DSINE_FROM_BLENDER, np.float32)
                n3_mv /= np.linalg.norm(n3_mv, axis=-1, keepdims=True) + 1e-8
                npri_mv = eng.dsine_normal(np.ascontiguousarray(pbr_rgb_448))
                m_mv = (al_448 > 0.5)
                # Restrict to detected face bbox only when SCRFD confidence >= 0.35 (else fall back to full alpha mask)
                d_mv = dets.get(vp)
                if d_mv is not None and d_mv.get("bbox") is not None and float(d_mv.get("det_score", 0.0)) >= 0.35:
                    sx = NORMAL_SIZE / float(pbr_bgr.shape[1])
                    sy = NORMAL_SIZE / float(pbr_bgr.shape[0])
                    pad = float(d_mv.get("pad", 0))
                    bx0 = max(0, int((d_mv["bbox"][0] - pad) * sx))
                    by0 = max(0, int((d_mv["bbox"][1] - pad) * sy))
                    bx1 = min(NORMAL_SIZE, int((d_mv["bbox"][2] - pad) * sx))
                    by1 = min(NORMAL_SIZE, int((d_mv["bbox"][3] - pad) * sy))
                    if (bx1 - bx0) >= 32 and (by1 - by0) >= 32:
                        bm = np.zeros_like(m_mv)
                        bm[by0:by1, bx0:bx1] = True
                        m_mv = m_mv & bm
                m_mv = cv2.erode(m_mv.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                if m_mv.sum() >= 200:
                    dots_mv = np.clip((n3_mv * npri_mv).sum(-1), -1, 1)
                    ang_mv = np.degrees(np.arccos(dots_mv))[m_mv]
                    rel3_mv = float(np.degrees(np.arccos(np.clip(n3_mv[m_mv][:, 2], -1, 1))).mean())
                    relp_mv = float(np.degrees(np.arccos(np.clip(npri_mv[m_mv][:, 2], -1, 1))).mean())
                    rr_mv = rel3_mv / relp_mv if relp_mv > 1e-6 else None
                    mv_rep[view] = {
                        "mean_deg": _f(ang_mv.mean(), 3), "p90_deg": _f(np.percentile(ang_mv, 90), 3),
                        "relief_3d_mean_tilt_deg": _f(rel3_mv, 3), "relief_prior_mean_tilt_deg": _f(relp_mv, 3),
                        "relief_ratio_3d_vs_prior": _f(rr_mv), "mask_px": int(m_mv.sum()),
                    }
                    J.hi("FACE_MULTIVIEW_NORMAL_COLLAPSE", "multiview_normal_mean_deg", mv_rep[view]["mean_deg"],
                         label=f"{view} normal mean_deg")
                    J.lo("FACE_MULTIVIEW_NORMAL_COLLAPSE", "multiview_relief_ratio", mv_rep[view]["relief_ratio_3d_vs_prior"],
                         label=f"{view} relief_ratio")
            if ("p90", "normal") in imgs:
                _, p90_rgb, p90_a = imgs[("p90", "normal")]
                ys, xs = np.where(p90_a > 0.5)
                if ys.size >= 200:
                    fg_h = float(ys.max() - ys.min() + 1)
                    fg_w = float(xs.max() - xs.min() + 1)
                    aspect = fg_w / max(fg_h, 1.0)
                    n_p90 = p90_rgb[p90_a > 0.5].astype(np.float32) * 2.0 - 1.0
                    nx_std = float(n_p90[:, 0].std())
                    mv_rep["p90"] = {"profile_depth_aspect": _f(aspect, 3), "profile_nx_std": _f(nx_std, 3), "fg_px": int(ys.size)}
                    if "profile_depth_aspect_fail" in th and aspect < th["profile_depth_aspect_fail"]:
                        J.add("FACE_MULTIVIEW_NORMAL_COLLAPSE", "FAIL",
                              f"p90 profile_depth_aspect={aspect:.3f} < fail {th['profile_depth_aspect_fail']} (flat billboard profile)",
                              profile_depth_aspect=_f(aspect, 3))
            rep["multiview_normal_relief"] = mv_rep
            t = lap("normal_ms", t)

            # ---- 6. hands ------------------------------------------------------------------------------
            hrep, h_items, h_skipped, h_ms = hand_future.result()
            hand_done = True
            for flag, sev, reason in h_items:
                J.add(flag, sev, reason)
            skipped.update(h_skipped)
            rep["hands"] = hrep
            tm["hands_worker_ms"] = h_ms  # ran concurrently with the face lenses
            t = lap("hands_ms", t)

            # ---- 6b. optional full-body pose / limb symmetry & 2D-ref DINO structure check -----------
            fb_explicit = bool(fullbody_pbr)
            fb_path = fullbody_pbr
            if not fb_path:
                cand_fb = roi / "fullbody_front_pbr.png"
                if cand_fb.is_file():
                    fb_path = str(cand_fb)
            body_rep: dict = {}
            if fb_explicit and not os.path.isfile(fb_path):
                skipped["fullbody_pose"] = f"fullbody_pbr not found: {fb_path}"
                J.add("FULLBODY_PBR_NOT_FOUND", "WARN", skipped["fullbody_pose"])
            elif fb_path and os.path.isfile(fb_path):
                try:
                    fb_bgr, _, _ = read_rgba(fb_path)
                    pres = eng.pose(fb_bgr)
                    if pres is None:
                        body_rep = {"detected": False}
                        J.add("BODY_POSE_ANATOMY_COLLAPSE", "FAIL", "MediaPipe PoseLandmarker failed to detect a human body on fullbody_front_pbr")
                    else:
                        lm = pres["lm"]
                        H_fb, W_fb = float(fb_bgr.shape[0]), float(fb_bgr.shape[1])
                        xy_px = np.column_stack([lm[:, 0] * W_fb, lm[:, 1] * H_fb])
                        # Key landmarks: 0 nose, 11/12 shoulders, 13/14 elbows, 15/16 wrists, 23/24 hips, 25/26 knees, 27/28 ankles
                        def seg_len(a, b):
                            return float(np.linalg.norm(xy_px[a] - xy_px[b]))
                        def pt_vis(i):
                            x, y, _, v = lm[i]
                            return bool(v >= 0.45 and -0.02 <= x <= 1.02 and -0.02 <= y <= 1.02)

                        # Guard against portrait / half-body crops passed to --fullbody-pbr:
                        # only evaluate vertical ordering & limb pairs whose endpoints are actually visible in-frame.
                        core_vis = all(pt_vis(i) for i in (0, 11, 12, 23, 24))
                        legs_vis = all(pt_vis(i) for i in (25, 26, 27, 28))
                        sh_y = 0.5 * (lm[11, 1] + lm[12, 1])
                        hip_y = 0.5 * (lm[23, 1] + lm[24, 1])
                        knee_y = 0.5 * (lm[25, 1] + lm[26, 1])
                        ank_y = 0.5 * (lm[27, 1] + lm[28, 1])
                        if core_vis and legs_vis:
                            order_ok = bool(lm[0, 1] < sh_y < hip_y < knee_y < ank_y)
                        elif core_vis:
                            order_ok = bool(lm[0, 1] < sh_y < hip_y)
                        else:
                            order_ok = True  # head-only/bust crop: don't assert full-body ordering

                        pair_defs = {
                            "upper_arm": ((11, 13), (12, 14)),
                            "forearm": ((13, 15), (14, 16)),
                            "thigh": ((23, 25), (24, 26)),
                            "shin": ((25, 27), (26, 28)),
                        }
                        asyms = {}
                        for k, ((a0, a1), (b0, b1)) in pair_defs.items():
                            if pt_vis(a0) and pt_vis(a1) and pt_vis(b0) and pt_vis(b1):
                                la, lb = seg_len(a0, a1), seg_len(b0, b1)
                                asyms[k] = _f(abs(la - lb) / max(la, lb, 1e-6))
                        max_asym = max(asyms.values()) if asyms else None
                        body_h = max(float(((ank_y if legs_vis else hip_y) - lm[0, 1]) * H_fb), 1e-6)
                        sh_w = seg_len(11, 12)
                        hip_w = seg_len(23, 24)
                        body_rep = {
                            "detected": True,
                            "fullbody_visible": bool(core_vis and legs_vis),
                            "torso_visible": bool(core_vis),
                            "anatomical_order_ok": order_ok,
                            "limb_length_asym": asyms,
                            "max_limb_asym": _f(max_asym) if max_asym is not None else None,
                            "shoulder_to_height_ratio": _f(sh_w / body_h) if core_vis else None,
                            "hip_to_height_ratio": _f(hip_w / body_h) if core_vis else None,
                        }
                        if not core_vis:
                            skipped["fullbody_pose"] = "input image is a bust/portrait crop (hips/legs not visible in frame)"
                        else:
                            if not order_ok:
                                J.add("BODY_POSE_ANATOMY_COLLAPSE", "FAIL", "full-body keypoint vertical ordering inverted (nose/shoulders/hips/knees/ankles)")
                            if max_asym is not None:
                                J.hi("BODY_POSE_ANATOMY_COLLAPSE", "body_limb_asym", max_asym, label="max_limb_asym")
                    # Full-body DINOv2 global structure similarity: use explicit --ref-fullbody, or verify --ref-face depicts a full body
                    ref_full = None
                    ref_full_src = None
                    if ref_fullbody:
                        if not os.path.isfile(ref_fullbody):
                            skipped["fullbody_dino"] = f"ref_fullbody not found: {ref_fullbody}"
                            J.add("REF_FULLBODY_NOT_FOUND", "WARN", skipped["fullbody_dino"])
                        else:
                            try:
                                ref_full = read_rgba(ref_fullbody)[0]
                                ref_full_src = "ref_fullbody"
                            except OSError as e:
                                skipped["fullbody_dino"] = f"cannot read ref_fullbody {ref_fullbody}: {e}"
                                J.add("REF_FULLBODY_NOT_FOUND", "WARN", skipped["fullbody_dino"])
                    elif ref_face and os.path.isfile(ref_face):
                        try:
                            cand_ref = read_rgba(ref_face)[0]
                        except OSError:
                            cand_ref = None
                        if cand_ref is not None:
                            is_fb, fb_reason = _is_fullbody_reference(eng, cand_ref, R)
                            if is_fb:
                                ref_full = cand_ref
                                ref_full_src = "ref_face"
                            else:
                                skipped["fullbody_dino"] = f"skipped fullbody_dino_cos: {fb_reason}"
                    if ref_full is not None:
                        fb224 = _letterbox_square(fb_bgr, ALIGN_SIZE)
                        rf224 = _letterbox_square(ref_full, ALIGN_SIZE)
                        f_fb = eng.dino_tokens(fb224).mean(dim=0)
                        f_rf = eng.dino_tokens(rf224).mean(dim=0)
                        f_fb = f_fb / (f_fb.norm() + 1e-8)
                        f_rf = f_rf / (f_rf.norm() + 1e-8)
                        b_cos = float((f_fb * f_rf).sum().cpu().item())
                        body_rep["fullbody_dino_cos"] = _f(b_cos)
                        body_rep["fullbody_ref_source"] = ref_full_src
                        J.lo("BODY_STRUCTURE_MISMATCH", "body_dino_cos", body_rep["fullbody_dino_cos"], label="fullbody_dino_cos")
                except Exception as e:  # noqa: BLE001
                    skipped["fullbody_pose"] = f"pose evaluation error: {type(e).__name__}: {e}"
            else:
                skipped["fullbody_pose"] = "no --fullbody-pbr or fullbody_front_pbr.png supplied"
            rep["fullbody_pose"] = body_rep
            t = lap("fullbody_ms", t)

            status, flags, warns, details = J.finalize()
            rep.update({"status": status, "flags": flags, "warnings": warns, "flag_details": details, "skipped": skipped})
            th_pub = {k: v for k, v in th.items() if not k.startswith("_")}
            rep["thresholds"] = {"source": th["_source"], "style": style, "provisional": th["_provisional"],
                                 "status_note": th["_status"], "values": th_pub}
            rep["environment"] = eng.info()

            # ---- 7. strip (annotated for humans + clean unannotated for Tier-3 blind critic) -----------
            strip_path = out / "qa_learned_face_strip.png"
            clean_strip_path = out / "qa_learned_face_strip_clean.png"
            written_strips: dict[str, str] = {}
            for is_ann, spath, key_name in ((True, strip_path, "strip"), (False, clean_strip_path, "strip_clean")):
                try:
                    im_s = render_strip(eng, rep, imgs, A3, Am, R, primary_key, annotate=is_ann)
                    _imwrite_png_unicode(spath, im_s, compression=1)
                    written_strips[key_name] = str(spath)
                except Exception as e:  # never lose the JSON because of a drawing/IO bug
                    rep.setdefault("errors", []).append(f"{key_name}: {type(e).__name__}: {e}")
            if debug:
                try:
                    write_debug(out, crops3, dbg_normals, R)
                except Exception as e:
                    rep.setdefault("errors", []).append(f"debug: {type(e).__name__}: {e}")
            t = lap("strip_ms", t)
            tm["total_ms"] = _f((time.perf_counter() - t0) * 1000, 1)
            rep["timings_ms"] = tm
            rep_path = out / "learned_optics_report.json"
            rep["outputs"] = {"report": str(rep_path), **written_strips}
            rep = _sanitize_json(rep)
            rep_path.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
            code = 1 if (strict and status == "FAIL") else 0
            return rep, code
        finally:
            if not hand_done:
                try:
                    hand_future.result()
                except Exception:
                    pass


def hands_job(eng: Engine, hand_files: dict, th: dict):
    """mediapipe HandLandmarker over hand_{l|r}_{pbr|clay}.png. Runs on the engine pool (one job at a time).
    -> (report dict, [(flag, severity, reason)], skipped dict, elapsed ms)"""
    import cv2
    np = eng.np
    t = time.perf_counter()
    hrep, items, skipped = {}, [], {}
    for side in HAND_SIDES:
        files = hand_files.get(side, {})
        if not files:
            skipped[f"hand_{side}"] = f"hand_{side}_{{pbr|clay}}.png missing"
            continue
        per: dict = {}
        best = None
        for ps in HAND_PASSES:
            if ps not in files:
                continue
            try:
                bgr = read_rgba(files[ps])[0]
            except Exception as e:  # noqa: BLE001
                per[ps] = {"error": str(e)}
                continue
            h, pad = eng.hand(bgr), 0
            if h is None:  # palm detector also dislikes frame-filling hands -> one padded retry
                pad = int(round(max(bgr.shape[:2]) * 0.25))
                h = eng.hand(cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=BG_BGR))
            if h is None:
                per[ps] = {"detected": False}
                continue
            Wp, Hp = bgr.shape[1] + 2 * pad, bgr.shape[0] + 2 * pad
            r = {"detected": True, "score": _f(h["score"]), "handedness": h["handedness"], "padded_retry": bool(pad),
                 "keypoints_px": [[_f(x * Wp - pad, 1), _f(y * Hp - pad, 1)] for x, y, _ in h["lm"]]}
            w = h["world"] if h["world"] is not None else h["lm"]
            palm = float(np.linalg.norm(w[9] - w[0]))
            ratios = {}
            for fname, ch in FINGERS.items():  # MCP (CMC for the thumb) -> tip chain length / palm length
                L = sum(float(np.linalg.norm(w[ch[i + 1]] - w[ch[i]])) for i in range(len(ch) - 1))
                ratios[fname] = _f(L / palm if palm > 1e-9 else None)
            tips = [4, 8, 12, 16, 20]
            fused = sum(1 for a, b in zip(tips[1:], tips[2:])
                        if palm > 1e-9 and float(np.linalg.norm(w[a] - w[b])) / palm < th["hand_tip_fuse_ratio"])
            r.update({"palm_len": _f(palm, 5), "finger_ratios": ratios, "fused_tip_pairs": fused})
            r["missing_fingers"] = [k for k, v in ratios.items() if v is not None and v < th["hand_finger_ratio_min"]]
            r["overlong_fingers"] = [k for k, v in ratios.items() if v is not None and v > th["hand_finger_ratio_max"]]
            per[ps] = r
        # Prefer PBR when PBR detects cleanly (>= 0.85), else pick whichever of pbr/clay has the higher score
        valid_passes = [(ps, r) for ps, r in per.items() if r.get("detected")]
        if valid_passes:
            pbr_r = per.get("pbr")
            if pbr_r and pbr_r.get("detected") and (pbr_r.get("score") or 0.0) >= 0.85:
                best = ("pbr", pbr_r)
            else:
                best = max(valid_passes, key=lambda item: (item[1].get("score") or 0.0, item[0] == "pbr"))
        hrep[side] = {"passes": per, "best_pass": best[0] if best else None}
        F = "HAND_ANATOMY_COLLAPSE"
        if per and all("error" in v for v in per.values()):
            skipped[f"hand_{side}"] = (
                f"hand_{side} image read error(s): " + "; ".join(f"{k}: {v['error']}" for k, v in per.items())
            )
            continue
        if best is None:
            items.append((F, "FAIL", f"hand_{side}: no hand detected on {sorted(files)}"))
            continue
        r = best[1]
        hand_score_warn = th.get("hand_score_warn", th.get("hand_score_fail", 0.50))
        if (r["score"] or 0) < hand_score_warn:
            items.append((F, "WARN", f"hand_{side}: low handedness score {r['score']}"))
        if r["missing_fingers"]:
            items.append((F, "FAIL", f"hand_{side}: collapsed/missing fingers {r['missing_fingers']}"))
        if r["overlong_fingers"]:
            items.append((F, "WARN", f"hand_{side}: over-long finger chains {r['overlong_fingers']}"))
        if r["fused_tip_pairs"] >= 2:
            items.append((F, "FAIL", f"hand_{side}: {r['fused_tip_pairs']} fused fingertip pairs (mitten)"))
    return hrep, items, skipped, _f((time.perf_counter() - t) * 1000, 1)


# ---------------------------------------------------------------------------------------------
# Visuals
# ---------------------------------------------------------------------------------------------
def _txt(img, s, org, color=(235, 235, 235), scale=0.5, th=1):
    """Readable label: dark translucent box + single-pass text (OpenCV 5 changes glyph advance with thickness,
    so the classic thick-black-outline trick produces doubled/ghosted strings)."""
    import cv2
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    x0, y0, x1, y1 = max(0, x - 3), max(0, y - h - 4), min(img.shape[1], x + w + 3), min(img.shape[0], y + base + 2)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1].astype("float32") * 0.35).astype("uint8")
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _draw_lmk(img, l106, M=None, color=(0, 255, 0)):
    import cv2
    np = _np()
    if l106 is None:
        return
    p = transform_pts(l106, M) if M is not None else np.asarray(l106)
    for q in p:
        cv2.circle(img, (int(round(q[0])), int(round(q[1]))), 2, color, -1, cv2.LINE_AA)
    a, b = p[L106["pupil_l"]], p[L106["pupil_r"]]
    cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 200, 0), 1, cv2.LINE_AA)
    mid = (a + b) / 2
    d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
    n = np.array([-d[1], d[0]])
    L = np.linalg.norm(b - a) * 2.2
    cv2.line(img, tuple(int(v) for v in mid - n * L * 0.6), tuple(int(v) for v in mid + n * L), (255, 200, 0), 1, cv2.LINE_AA)


def _panel_missing(msg):
    np = _np()
    p = np.full((512, 512, 3), 24, np.uint8)
    _txt(p, msg, (16, 256), (80, 80, 255), 0.55)
    return p


def _square_crop_M(bbox, out=512, expand=1.6):
    np = _np()
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * expand
    k = out / s
    return np.array([[k, 0, out / 2 - k * cx], [0, k, out / 2 - k * cy]], np.float64)


def render_strip(eng, rep, imgs, A3, Am, R, primary_key, annotate: bool = True):
    import cv2
    np = eng.np
    status_col = {"PASS": (80, 220, 80), "WARN": (0, 200, 255), "FAIL": (60, 60, 255)}[rep["status"]]
    # panel 1: 2D reference face
    if R is not None and R.get("face") is not None:
        M = _square_crop_M(R["face"]["bbox"])
        p1 = cv2.warpAffine(R["image"], M, (512, 512), flags=cv2.INTER_LINEAR, borderValue=BG_BGR)
        _draw_lmk(p1, R["face"]["l106"], M)
        if annotate:
            mr = rep["landmarks"].get("ref", {})
            _txt(p1, "2D REF FACE + 106 LANDMARKS", (10, 22), scale=0.55)
            _txt(p1, f"det={R['face']['det_score']:.3f}  crop={R.get('crop')}", (10, 44))
            if mr.get("valid"):
                _txt(p1, f"roll={mr['roll_deg']:+.1f}  ipd/w={mr['ipd_face_width']}  eye-mouth={mr['eye_mouth_ratio']}", (10, 66))
    else:
        reason = "NO --ref-face" if not rep["inputs"].get("ref_face") else "NO FACE IN 2D REF"
        p1 = _panel_missing(reason) if annotate else np.full((512, 512, 3), 24, np.uint8)
        if annotate:
            _txt(p1, "2D REF FACE", (10, 22), scale=0.55)
    # panel 2: glossy matcap + symmetry overlay
    if ("front", "matcap") in imgs:
        roi = imgs[("front", "matcap")][0]
        pad = 0
        sx = 512.0 / roi.shape[1]
        sy = 512.0 / roi.shape[0]
        p2 = roi.copy() if roi.shape[:2] == (512, 512) else cv2.resize(roi, (512, 512), interpolation=cv2.INTER_AREA)
        # same camera as the PBR tile -> overlay the PBR landmark fit (glossy specular strips can derail the
        # 2d106 regressor on the matcap itself; its own fit is still reported as landmarks.3d_front_matcap)
        src = A3 if (A3 is not None and A3.get("l106") is not None) else Am
        if src is not None and src.get("l106") is not None:
            l = (src["l106"] - pad) * np.array([sx, sy], np.float64)
            _draw_lmk(p2, l, None, (0, 220, 255))
            pl, pr = l[L106["pupil_l"]], l[L106["pupil_r"]]
            ex = (pr - pl) / (np.linalg.norm(pr - pl) + 1e-9)
            mid = (pl + pr) / 2
            for a, b in CONTOUR_PAIRS:  # mirror image-left contour across the pupil midline, link to its partner
                q = l[a] - mid
                mq = mid + q - 2 * np.dot(q, ex) * ex
                cv2.line(p2, tuple(int(v) for v in mq), tuple(int(v) for v in l[b]), (60, 60, 255), 1, cv2.LINE_AA)
                cv2.circle(p2, tuple(int(v) for v in mq), 3, (60, 60, 255), 1, cv2.LINE_AA)
        if annotate:
            det = rep["detection"].get("front", {}).get("matcap", {})
            m = rep["landmarks"].get("3d_front") or rep["landmarks"].get("3d_front_matcap") or {}
            mm = rep["landmarks"].get("3d_front_matcap") or {}
            _txt(p2, "3D GLOSSY MATCAP (FRONT) + MIRROR SYMMETRY", (10, 22), scale=0.55)
            _txt(p2, f"det={det.get('det_score')}  contour_asym={m.get('contour_asym_ipd')} IPD", (10, 44))
            if mm.get("valid"):
                _txt(p2, f"matcap-own fit: roll={mm['roll_deg']:+.1f} asym={mm['contour_asym_ipd']}", (10, 66), (200, 200, 200), 0.45)
            _txt(p2, "red = mirrored left contour -> right partner", (10, 500), (180, 180, 255), 0.45)
    else:
        p2 = _panel_missing("face_front_matcap.png MISSING") if annotate else np.full((512, 512, 3), 24, np.uint8)
    # panel 3: PBR + landmarks + scores
    key3 = ("front", "pbr") if ("front", "pbr") in imgs else primary_key
    if key3 is not None:
        roi = imgs[key3][0]
        pad = 0
        sx = 512.0 / roi.shape[1]
        sy = 512.0 / roi.shape[0]
        p3 = roi.copy() if roi.shape[:2] == (512, 512) else cv2.resize(roi, (512, 512), interpolation=cv2.INTER_AREA)
        if A3 is not None and A3.get("l106") is not None and key3 == primary_key:
            _draw_lmk(p3, (A3["l106"] - pad) * np.array([sx, sy], np.float64), None, (0, 255, 0))
        if annotate:
            m = rep["landmarks"].get("3d_front", {})
            det = rep["detection"].get(key3[0], {}).get(key3[1], {})
            lines = [f"3D {key3[1].upper()} FACE (FRONT)  det={det.get('det_score')}"]
            if m.get("valid"):
                lines.append(f"roll={m['roll_deg']:+.1f}  nose={m['nose_offset_ipd']:+.3f}  mouth={m['mouth_offset_ipd']:+.3f} IPD")
            if rep["identity"]:
                lines.append(f"ArcFace cos vs 2D = {rep['identity']['arcface_cosine']}")
            if rep["structure"]:
                s = rep["structure"]
                lines.append(f"DINO mean={s['dino_patch_cos_mean']} p10={s['dino_patch_cos_p10']}  LPIPS={s['lpips_alex']}")
            if rep["normal_relief"]:
                n = rep["normal_relief"]
                lines.append(f"normal vs DSINE: mean={n['mean_deg']} p90={n['p90_deg']} deg")
            for i, s in enumerate(lines):
                _txt(p3, s, (10, 22 + 22 * i), scale=0.5 if i else 0.55)
            y = max(145, 512 - 14 - 20 * (len(rep["flags"]) + len(rep["warnings"])))
            _txt(p3, f"LEARNED OPTICS: {rep['status']} ({rep['style']})", (10, y - 6), status_col, 0.6, 2)
            for f in rep["flags"]:
                y += 20
                _txt(p3, f"FAIL {f}", (10, y), (60, 60, 255), 0.45)
            for w in rep["warnings"]:
                y += 20
                _txt(p3, f"WARN {w}", (10, y), (0, 200, 255), 0.45)
    else:
        p3 = _panel_missing("NO 3D FRONT FACE ROI") if annotate else np.full((512, 512, 3), 24, np.uint8)
    strip = np.concatenate([p1, p2, p3], 1)
    for x in (511, 1023):
        strip[:, x:x + 2] = (90, 90, 90)
    return strip


def write_debug(out: Path, crops3, dbg_normals, R):
    import cv2
    np = _np()
    tiles = []
    if crops3 is not None:
        a3, _, ref_m, a3_m = crops3
        tiles += [cv2.resize(x, (NORMAL_SIZE, NORMAL_SIZE)) for x in (ref_m, a3_m)]
    if dbg_normals is not None:
        npri, n3, mask = dbg_normals

        def viz(n):
            v = ((n + 1) * 127.5).clip(0, 255).astype(np.uint8)[..., ::-1].copy()
            v[~mask] = (v[~mask] * 0.35).astype(np.uint8)
            return v

        ang = np.degrees(np.arccos(np.clip((npri * n3).sum(-1), -1, 1)))
        heat = cv2.applyColorMap((np.clip(ang / 60.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat[~mask] = 0
        tiles += [viz(npri), viz(n3), heat]
    if tiles:
        _imwrite_png_unicode(out / "qa_learned_debug_aligned.png", np.concatenate(tiles, 1), compression=1)


# ---------------------------------------------------------------------------------------------
# Self-test, server, client
# ---------------------------------------------------------------------------------------------
def selftest(device: str) -> int:
    np = _np()
    t = time.perf_counter()
    eng = Engine(device)
    eng._ensure_pose()  # pre-download + load pose_landmarker_lite.task so offline --fullbody-pbr works
    info = eng.info()
    print(json.dumps(_sanitize_json(info), indent=2, allow_nan=False))
    rng = np.random.default_rng(0)
    img = (rng.random((512, 512, 3)) * 255).astype(np.uint8)
    bench = {}
    for name, fn in (("scrfd_detect_512", lambda: eng.detect(img)),
                     ("dinov2_224", lambda: eng.dino_tokens(img[:224, :224])),
                     ("lpips_224", lambda: eng.lpips_map(img[:224, :224], img[1:225, 1:225])),
                     ("dsine_448", lambda: eng.dsine_normal(img[:448, :448])),
                     ("mediapipe_hand_512", lambda: eng.hand(img)),
                     ("mediapipe_pose_512", lambda: eng.pose(img))):
        fn()  # warm-up
        t1 = time.perf_counter()
        for _ in range(3):
            fn()
        if eng.device == "cuda":
            eng.torch.cuda.synchronize()
        bench[name] = _f((time.perf_counter() - t1) * 1000 / 3, 2)
    if device == "cuda":
        cuda_provs = [v for v in eng.ort_providers.values() if v != "n/a"]
        ok = (eng.device == "cuda") and bool(cuda_provs) and all(v == "CUDAExecutionProvider" for v in cuda_provs)
        if ok:
            status_msg = "OK"
        elif eng.device != "cuda":
            status_msg = "DEGRADED (CUDA requested but fell back to CPU)"
        elif not cuda_provs:
            status_msg = "DEGRADED (no active ORT execution providers found)"
        else:
            status_msg = "DEGRADED (ORT not on CUDA)"
    else:
        ok = True
        status_msg = "OK"
    print(json.dumps(_sanitize_json({"selftest": status_msg, "warm_ms": bench,
                                     "total_s": _f(time.perf_counter() - t, 2)}), indent=2, allow_nan=False))
    return 0 if ok else 1


def _parse_hostport(hostport: str) -> tuple[str, int]:
    """Parse HOST, PORT, HOST:PORT, or [IPv6]:PORT cleanly."""
    s = (hostport or "").strip()
    if not s:
        return "127.0.0.1", DEFAULT_PORT
    if s.startswith("["):
        rb = s.find("]")
        if rb < 0:
            raise ValueError(f"invalid --serve address (unclosed '['): {hostport!r}")
        host = s[1:rb] or "127.0.0.1"
        rest = s[rb + 1:]
        if not rest:
            port = DEFAULT_PORT
        elif rest.startswith(":"):
            port_s = rest[1:].strip()
            port = int(port_s) if port_s else DEFAULT_PORT
        else:
            raise ValueError(f"invalid --serve address: {hostport!r}")
    elif ":" in s:
        host, _, port_s = s.rpartition(":")
        host = host.strip() or "127.0.0.1"
        port = int(port_s.strip()) if port_s.strip() else DEFAULT_PORT
    elif s.isdigit():
        host = "127.0.0.1"
        port = int(s)
    else:
        host = s
        port = DEFAULT_PORT
    if not (1 <= port <= 65535):
        raise ValueError(f"invalid --serve port {port} (must be 1..65535)")
    return host, port


def serve(hostport: str, device: str) -> int:
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    try:
        host, port = _parse_hostport(hostport)
    except ValueError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    eng = Engine(device)
    eng.warmup()
    _log(f"models warm on {eng.device} (load {eng.timings_load_ms.get('total')} ms, warmup {eng.timings_load_ms.get('warmup')} ms); "
         f"serving http://{host}:{port}")
    app = FastAPI(title="learned_optics", version=TOOL_VERSION)

    class CharacterReq(BaseModel):
        roi_dir: str
        ref_face: str | None = None
        style: str = "realistic"
        out_dir: str | None = None
        thresholds: str | None = None
        strict: bool = False
        debug: bool = False
        fullbody_pbr: str | None = None
        ref_fullbody: str | None = None

    @app.get("/health")
    def health():
        return _sanitize_json({"ok": True, "tool": "learned_optics", "version": TOOL_VERSION, **eng.info()})

    def character(req):
        if not Path(req.roi_dir).is_dir():
            raise HTTPException(status_code=400, detail=f"roi_dir not found: {req.roi_dir}")
        if req.style not in ("realistic", "stylized"):
            raise HTTPException(status_code=400, detail="style must be realistic|stylized")
        t = time.perf_counter()
        rep, code = run_character(
            eng, req.roi_dir, req.ref_face, req.style, req.out_dir, req.thresholds,
            req.strict, req.debug, req.fullbody_pbr, req.ref_fullbody,
        )
        rep["server_ms"] = _f((time.perf_counter() - t) * 1000, 1)
        return _sanitize_json({"exit_code": code, "report": rep})

    # real (non-string) annotation: `from __future__ import annotations` + a locally defined model would otherwise
    # make FastAPI treat `req` as a query parameter (HTTP 422)
    character.__annotations__ = {"req": CharacterReq}
    app.post("/character")(character)

    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def call_server(url: str, payload: dict, timeout: float = 180.0) -> dict | None:
    if not isinstance(url, str) or not url.lower().startswith(("http://", "https://")):
        sys.stderr.write(f"error: invalid --server URL (must start with http:// or https://): {url!r}\n")
        raise SystemExit(2)
    req = urllib.request.Request(url.rstrip("/") + "/character",
                                 data=json.dumps(_sanitize_json(payload), allow_nan=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        sys.stderr.write(f"learned_optics server error {e.code}: {e.read().decode('utf-8', 'replace')}\n")
        raise SystemExit(2)
    except (json.JSONDecodeError, ValueError) as e:
        sys.stderr.write(f"learned_optics server returned invalid JSON ({e})\n")
        raise SystemExit(2)
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        _log(f"server {url} unreachable ({e}); running locally (cold start)")
        return None
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("report"), dict)
        or "exit_code" not in data
        or isinstance(data.get("exit_code"), bool)
    ):
        got = list(data.keys()) if isinstance(data, dict) else type(data).__name__
        sys.stderr.write(f"error: learned_optics server returned invalid payload (expected 'report' dict and 'exit_code', got {got})\n")
        raise SystemExit(2)
    try:
        data["exit_code"] = int(data["exit_code"])
    except (TypeError, ValueError):
        sys.stderr.write(f"error: learned_optics server returned non-integer 'exit_code': {data.get('exit_code')!r}\n")
        raise SystemExit(2)
    return data


def print_summary(rep: dict) -> None:
    lines = [f"LEARNED OPTICS [{rep['style']}]: {rep['status']}  flags={rep['flags']}  warnings={rep['warnings']}"]
    det = rep.get("detection", {}).get("front", {})
    lines.append("  front det: " + ", ".join(f"{k}={v.get('det_score')}" for k, v in det.items() if "det_score" in v))
    if rep.get("identity"):
        lines.append(f"  arcface_cosine={rep['identity'].get('arcface_cosine')}")
    if rep.get("structure"):
        s = rep["structure"]
        lines.append(f"  dino mean={s.get('dino_patch_cos_mean')} p10={s.get('dino_patch_cos_p10')} lpips={s.get('lpips_alex')}")
    if rep.get("normal_relief"):
        n = rep["normal_relief"]
        lines.append(f"  normal mean={n.get('mean_deg')} p90={n.get('p90_deg')}")
    for k, v in rep.get("skipped", {}).items():
        lines.append(f"  skipped {k}: {v}")
    lines.append(f"  total {rep.get('timings_ms', {}).get('total_ms')} ms  -> {rep.get('outputs', {}).get('report')}")
    print("\n".join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="learned_optics.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lens", nargs="?", choices=["character"], help="lens to run")
    ap.add_argument("--roi-dir")
    ap.add_argument("--ref-face")
    ap.add_argument("--ref-fullbody", default=None, help="optional full-body 2D reference concept for fullbody_dino_cos comparison")
    ap.add_argument("--fullbody-pbr", default=None, help="optional full-body front PBR render for MediaPipe Pose + full-body DINO check")
    ap.add_argument("--style", choices=["realistic", "stylized"], default="realistic")
    ap.add_argument("--out-dir")
    ap.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--server", default=None, help="use a running warm worker, e.g. http://127.0.0.1:8791")
    ap.add_argument("--serve", metavar="HOST:PORT", help="start the warm FastAPI worker")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--debug", action="store_true", help="also write qa_learned_debug_aligned.png")
    ap.add_argument("--json", action="store_true", help="print the full report JSON to stdout")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    if a.selftest:
        return selftest(a.device)
    if a.serve:
        return serve(a.serve, a.device)
    if a.lens != "character" or not a.roi_dir:
        ap.print_usage(sys.stderr)
        sys.stderr.write("error: `character --roi-dir <dir>` (or --serve / --selftest) is required\n")
        return 2
    if not Path(a.roi_dir).is_dir():
        sys.stderr.write(f"error: --roi-dir not found: {a.roi_dir}\n")
        return 2
    if a.thresholds and not Path(a.thresholds).is_file():
        sys.stderr.write(f"error: --thresholds not found: {a.thresholds}\n")
        return 2
    abspath = lambda p: str(Path(p).resolve()) if p else None  # noqa: E731
    payload = {"roi_dir": abspath(a.roi_dir), "ref_face": abspath(a.ref_face), "style": a.style, "out_dir": abspath(a.out_dir),
               "thresholds": abspath(a.thresholds), "strict": a.strict, "debug": a.debug,
               "fullbody_pbr": abspath(a.fullbody_pbr), "ref_fullbody": abspath(a.ref_fullbody)}
    server = a.server or os.environ.get("LEARNED_OPTICS_SERVER")
    resp = call_server(server, payload) if server else None
    if resp is not None:
        rep, code = resp["report"], int(resp["exit_code"])
    else:
        eng = Engine(a.device)
        rep, code = run_character(eng, payload["roi_dir"], payload["ref_face"], a.style, payload["out_dir"],
                                  payload["thresholds"], a.strict, a.debug, payload["fullbody_pbr"], payload["ref_fullbody"])
    if a.json:
        print(json.dumps(_sanitize_json(rep), indent=2, allow_nan=False))
    else:
        print_summary(rep)
    return code


if __name__ == "__main__":
    sys.exit(main())
