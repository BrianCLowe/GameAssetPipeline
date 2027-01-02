#!/usr/bin/env python3
"""Tier-3 Blind Adversarial Critic + "Stop Polishing Garbage" escalation gate.

The agent that built or patched an asset is the worst possible judge of it (sunk-cost
confirmation bias after dozens of fix iterations). This script prepares a *context-isolated*
review packet for a fresh, zero-history vision critic and routes the combined Tier-1 / Tier-2 /
Tier-3 evidence into exactly one action:

    SHIP                     -> proceed
    FIX_DOWNSTREAM           -> fix programmatically in Blender / UE scripts, re-run gates
    REJECT_UPSTREAM_REROLL   -> HARD STOP on polishing; re-roll 3D generation / swap pipeline

Sub-commands
------------
  build  (default)  Build a sanitized packet: brief + ref concept + <= 4 neutral-named strips,
                    prompt.md, verdict_schema.json. `--backend packet` (free) prints the exact
                    zero-history subagent instruction; `--backend fal` prepares (and, only with
                    --yes-paid, sends) a stateless fal.ai vision-LLM request.
  ingest            Validate a critic reply against the schema (+ anti-"looks fine" semantics)
                    and write blind_critic_verdict.json.
  route             Combine mesh / UE / learned-optics reports + verdict -> routing JSON.
                    Exit 0 SHIP, 1 FIX_DOWNSTREAM, 3 REJECT_UPSTREAM_REROLL,
                    4 SHIP-candidate but not final (no / unresolved blind-critic verdict), 2 error.
  --selftest        Router + schema + sanitizer + packet leak-scan self tests (no network).

Examples
--------
  python scripts/blind_critic.py --brief "Lovely medieval noblewoman in a fitted crimson wool tunic dress" \
      --ref-image concept/views/01_front.png --strip qa_learned_face_strip.png \
      --strip qa_garment_fit_optics_strip.png --out-dir C:/tmp/critic_run
  python scripts/blind_critic.py ingest --packet C:/tmp/critic_run/blind_critic_packet --verdict reply.json
  python scripts/blind_critic.py route --mesh-report mesh_qa_report.json \
      --learned-report learned_optics_report.json --verdict blind_critic_verdict.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
PACKET_DIRNAME = "blind_critic_packet"
MAX_PANELS = 4
MAX_LONG_SIDE_PX = 2048
PANEL_LETTERS = "ABCD"
DEFAULT_FAL_ENDPOINT = "openrouter/router/vision"
DEFAULT_FAL_MODEL = "google/gemini-2.5-pro"

ROUTE_SHIP = "SHIP"
ROUTE_DOWN = "FIX_DOWNSTREAM"
ROUTE_UP = "REJECT_UPSTREAM_REROLL"
ROUTE_ESCALATE = "ESCALATE_BLIND_CRITIC"
EXIT_NOT_FINAL = 4
ROUTE_EXIT = {ROUTE_SHIP: 0, ROUTE_DOWN: 1, ROUTE_UP: 3, ROUTE_ESCALATE: EXIT_NOT_FINAL}

NEXT_ACTION = {
    ROUTE_SHIP: "Ship: proceed to the next pipeline stage.",
    ROUTE_ESCALATE: (
        "ESCALATE: spawn a fresh zero-history Tier-3 blind critic on neutral 1:1 strips before shipping "
        "(builder agent may never self-certify SHIP or waive unresolved suspects)."
    ),
    ROUTE_DOWN: (
        "Fix programmatically in Blender/UE scripts (materials, UV gutters, colliders, garment conform, "
        "delighting), then re-run Gate 1/2 and a FRESH blind critic on a NEW packet."
    ),
    ROUTE_UP: (
        "HARD STOP on downstream polishing: do not smooth/sculpt/warp the collapsed mesh. Re-roll upstream "
        "3D generation (switch tripo_mv <-> hunyuan36_mv), improve the Stage-1/2 turnaround views, or swap to "
        "the MetaHuman head + garment-only pipeline."
    ),
}

# ---------------------------------------------------------------------------------------------
# Neutral panel descriptions (inferred from the ORIGINAL filename, emitted WITHOUT the filename)
# ---------------------------------------------------------------------------------------------
PANEL_DESCRIPTIONS: list[tuple[str, str]] = [
    ("learned_face", "Face close-up comparison, left to right: face crop from the 2D concept (dots mark detected "
                     "landmarks) | the 3D model's face in a glossy dark matcap that exposes surface lumps | the 3D "
                     "model's face with full textures."),
    ("garment_fit", "Garment-on-body fit diagnostics: horizontal cut-through cross-sections (garment outline vs. "
                    "body outline) and a heat-map of the gap between garment and body (hot = garment far from skin)."),
    ("face_roi", "Face close-ups of the 3D model from several angles (front, three-quarter, profile), in untextured "
                 "clay, glossy matcap and textured shading."),
    ("hand", "Close-ups of the 3D model's hands."),
    ("mesh_aov", "Full-body 3D model from four angles. Rows top to bottom: untextured clay (pure geometry), "
                 "false-color shading normals, lit textured render, mirror of a striped room (smooth panels show clean "
                 "bands, rippled ones broken bands; magenta = back faces, which are holes in the game)."),
    ("body_fit", "Garment worn on the target body, seen from several angles including overhead (fit and contact "
                 "check)."),
    ("reference_match", "2D concept silhouette overlaid on the 3D silhouette; red = 3D wider than concept, cyan = "
                        "3D missing volume."),
    ("ue_gpu", "In-engine renders of the 3D asset from several angles / render buffers."),
    ("turnaround", "Multi-view 2D concept turnaround (front / side / back)."),
]
FALLBACK_DESCRIPTION = "Diagnostic render of the 3D asset."
GENERATOR_TERMS = ("tripo", "hunyuan", "meshy", "rodin", "pixal", "flux", "comfy", "fal_3d", "qa_raw", "prepped")


def describe_panel(original_name: str) -> str:
    low = original_name.lower()
    for key, desc in PANEL_DESCRIPTIONS:
        if key in low:
            return desc
    return FALLBACK_DESCRIPTION


# ---------------------------------------------------------------------------------------------
# Verdict schema (JSON Schema 2020-12 subset; validated by the tiny stdlib validator below)
# ---------------------------------------------------------------------------------------------
_OBS = {"type": "string", "minLength": 8}
_LIST_OBS = {"type": "array", "items": {"type": "string", "minLength": 8}}

VERDICT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "BlindCriticVerdict",
    "description": "Tier-3 blind adversarial critic verdict. Defects first; vague praise is invalid.",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "what_shouldnt_be_there",
        "face_appeal_and_anatomy",
        "garment_contact_and_drape",
        "reference_fidelity",
        "player_ship_verdict",
        "confidence",
    ],
    "properties": {
        "what_shouldnt_be_there": {
            "type": "array",
            "description": "Pass-1 naive whole-frame scan, done FIRST. Empty only if truly nothing is off.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["panel", "region", "defect", "severity"],
                "properties": {
                    "panel": {"type": "string", "minLength": 1},
                    "region": {"type": "string", "minLength": 2},
                    "defect": {"type": "string", "minLength": 12},
                    "severity": {"enum": ["minor", "major", "critical"]},
                },
            },
        },
        "face_appeal_and_anatomy": {
            "type": "object",
            "additionalProperties": False,
            "required": ["verdict", "observations"],
            "properties": {
                "verdict": {"enum": ["PASS", "REJECT", "N/A"]},
                "observations": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["eyes", "nose", "mouth", "cheeks", "jawline", "skin_lumpiness"],
                    "properties": {k: _OBS for k in ("eyes", "nose", "mouth", "cheeks", "jawline", "skin_lumpiness")},
                },
            },
        },
        "garment_contact_and_drape": {
            "type": "object",
            "additionalProperties": False,
            "required": ["verdict", "floating_or_hovering_gaps", "clipping", "rigid_lampshade_artifacts", "observations"],
            "properties": {
                "verdict": {"enum": ["PASS", "REJECT", "N/A"]},
                "floating_or_hovering_gaps": _LIST_OBS,
                "clipping": _LIST_OBS,
                "rigid_lampshade_artifacts": _LIST_OBS,
                "observations": {"type": "string", "minLength": 12},
            },
        },
        "reference_fidelity": {
            "type": "object",
            "additionalProperties": False,
            "required": ["verdict", "biggest_deviation"],
            "properties": {
                "verdict": {"enum": ["PASS", "REJECT"]},
                "biggest_deviation": {"type": "string", "minLength": 12},
            },
        },
        "player_ship_verdict": {"enum": [ROUTE_SHIP, ROUTE_DOWN, ROUTE_UP]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}

_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


def _reject_nan_constant(tok: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {tok!r}")


def schema_validate(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Minimal JSON-Schema subset validator (type/enum/required/properties/additionalProperties/items/
    minLength/minimum/maximum). Top-level keys starting with "_" are treated as metadata and ignored."""
    errs: list[str] = []
    t = schema.get("type")
    if t and not _TYPE_CHECKS[t](value):
        return [f"{path}: expected {t}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, str) and len(value.strip()) < schema.get("minLength", 0):
        errs.append(f"{path}: string shorter than {schema['minLength']} chars (be specific)")
    if _TYPE_CHECKS["number"](value):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                errs.append(f"{path}: missing required key '{req}'")
        for k, v in value.items():
            if path == "$" and k.startswith("_"):
                continue
            if k in props:
                errs.extend(schema_validate(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected key '{k}'")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errs.extend(schema_validate(item, schema["items"], f"{path}[{i}]"))
    return errs


_VAGUE_RE = re.compile(
    r"^(it\s+)?(looks?|seems?|appears?)?\s*(fine|good|ok|okay|great|normal|correct|perfect|acceptable|nice|alright)"
    r"(\s+(to me|overall))?[.!]*$|^(no\s+(issues?|problems?|defects?)|none|nothing|n/?a|all\s+good|lgtm)[.!]*$",
    re.IGNORECASE,
)


def _iter_strings(obj: Any, path: str = "$") -> Iterable[tuple[str, str]]:
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not (path == "$" and k.startswith("_")):
                yield from _iter_strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{path}[{i}]")


def validate_verdict(verdict: Any, panel_names: Iterable[str] | None = None) -> tuple[list[str], list[str]]:
    """Schema + semantic validation. Returns (errors, warnings). Any error => verdict invalid."""
    errors = schema_validate(verdict, VERDICT_SCHEMA)
    warnings: list[str] = []
    if errors or not isinstance(verdict, dict):
        return errors, warnings
    enum_paths = {"$.face_appeal_and_anatomy.verdict", "$.garment_contact_and_drape.verdict",
                  "$.reference_fidelity.verdict", "$.player_ship_verdict"}
    for p, s in _iter_strings(verdict):
        if p in enum_paths or p.endswith(".severity"):
            continue
        if _VAGUE_RE.match(s.strip()):
            errors.append(f"{p}: vague '{s}' is invalid - describe the specific thing you saw")
    face = verdict["face_appeal_and_anatomy"]
    garm = verdict["garment_contact_and_drape"]
    ref = verdict["reference_fidelity"]
    ship = verdict["player_ship_verdict"]
    scan = verdict["what_shouldnt_be_there"]
    rejects = [n for n, sec in (("face_appeal_and_anatomy", face), ("garment_contact_and_drape", garm),
                                ("reference_fidelity", ref)) if sec["verdict"] == "REJECT"]
    if ship == ROUTE_SHIP and rejects:
        errors.append(f"player_ship_verdict SHIP contradicts REJECT in {rejects}")
    serious = [d for d in scan if d["severity"] in ("major", "critical")]
    if ship == ROUTE_SHIP and serious:
        errors.append(f"player_ship_verdict SHIP contradicts {len(serious)} major/critical Pass-1 defect(s)")
    if garm["verdict"] == "REJECT" and not (garm["floating_or_hovering_gaps"] or garm["clipping"]
                                            or garm["rigid_lampshade_artifacts"]):
        errors.append("garment_contact_and_drape REJECT must list at least one gap / clipping / lampshade item")
    if garm["verdict"] == "PASS" and garm["floating_or_hovering_gaps"]:
        warnings.append("garment PASS while listing floating/hovering gaps - check consistency")
    if ship == ROUTE_UP and face["verdict"] != "REJECT" and ref["verdict"] != "REJECT":
        warnings.append("REJECT_UPSTREAM_REROLL without a face/reference REJECT - critic reasoning may be thin")
    if ship != ROUTE_SHIP and not scan and not rejects:
        warnings.append(f"{ship} with an empty Pass-1 scan and no section REJECT - unexplained verdict")
    if panel_names is not None:
        allowed = {n.lower().removesuffix(".png") for n in panel_names}
        for i, d in enumerate(scan):
            if d["panel"].lower().removesuffix(".png") not in allowed:
                warnings.append(f"what_shouldnt_be_there[{i}].panel '{d['panel']}' is not a packet image {sorted(allowed)}")
    return errors, warnings


def extract_json_object(text: str) -> Any:
    """Parse a critic reply that may be wrapped in markdown fences or prose (rejects NaN/Infinity).

    Reasoning models may quote the prompt schema skeleton or emit scratch JSON before their final
    verdict. Prefer the LAST schema-valid verdict object across fenced and unfenced blocks, else
    the LAST object containing 'player_ship_verdict', else the last fenced / decoded JSON object.
    """
    text = text.strip()
    dec = json.JSONDecoder(parse_constant=_reject_nan_constant)
    last_err: Exception | None = None

    # 1. Try parsing the entire reply directly (fast path for pure JSON replies)
    try:
        val = json.loads(text, parse_constant=_reject_nan_constant)
        if isinstance(val, dict):
            return val
    except (json.JSONDecodeError, ValueError) as e:
        last_err = e

    # 2. Scan non-greedy fenced code blocks (handles multi-block replies)
    fenced_objs: list[dict[str, Any]] = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE):
        block = m.group(1).strip()
        if not block.startswith("{"):
            continue
        try:
            val = json.loads(block, parse_constant=_reject_nan_constant)
            if isinstance(val, dict):
                fenced_objs.append(val)
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e

    # 3. Scan '{' offsets across the full reply in chronological order with JSONDecoder.raw_decode
    decoded_objs: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
            if isinstance(obj, dict):
                decoded_objs.append(obj)
                pos = max(end, idx + 1)
                continue
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
        pos = idx + 1

    # Prefer the LAST schema-valid verdict object, then the LAST verdict-like object
    for pool in (decoded_objs, fenced_objs):
        valid = [o for o in pool if "player_ship_verdict" in o and not schema_validate(o, VERDICT_SCHEMA)]
        if valid:
            return valid[-1]
    for pool in (decoded_objs, fenced_objs):
        verdict_like = [o for o in pool if "player_ship_verdict" in o]
        if verdict_like:
            return verdict_like[-1]
    if fenced_objs:
        return fenced_objs[-1]
    if decoded_objs:
        return decoded_objs[-1]

    if last_err is not None:
        raise last_err
    raise json.JSONDecodeError("No JSON object found in critic reply", text, 0)


# ---------------------------------------------------------------------------------------------
# Escalation gate
# ---------------------------------------------------------------------------------------------
def leading_token(flag: Any) -> str:
    """'GARMENT_COLLAR_FLOATING_GAP (collar_rim p95 18.3 mm > 12.0 mm)' -> 'GARMENT_COLLAR_FLOATING_GAP'.
    Preserves SLOT_<Material Name With Spaces>_<ISSUE> tokens by stripping trailing '(...)' first
    and normalizing internal spaces in SLOT_ tokens to '_'."""
    if isinstance(flag, dict):
        flag = next((flag[k] for k in ("flag", "code", "name", "id") if isinstance(flag.get(k), str)), "")
    s = str(flag).strip()
    if not s:
        return ""
    head = re.split(r"\s*[(:\[]", s, maxsplit=1)[0].strip()
    if head.upper().startswith("SLOT_"):
        return re.sub(r"\s+", "_", head).upper()
    m = re.match(r"[^\s(:\[]+", head)
    return (m.group(0) if m else head).upper()


_UP_HARD = [
    (re.compile(r"(^|_)FACE_DETECTION_COLLAPSE$"), "face detection collapse (deformed / non-human face)"),
    (re.compile(r"(^|_)FACE_IDENTITY_DRIFT$"), "face identity drift below calibration floor (different person vs concept)"),
    (re.compile(r"(^|_)HAND_ANATOMY_COLLAPSE$"), "hand anatomy collapse (fused / missing fingers)"),
    (re.compile(r"(^|_)BODY_POSE_ANATOMY_COLLAPSE$"), "full-body pose / limb anatomy collapse"),
]
_FACE_CAMO = re.compile(r"(^|_)FACE_(NORMAL_RELIEF_CAMOUFLAGE|MULTIVIEW_NORMAL_COLLAPSE)$")
_FACE_GEOM = re.compile(
    r"FACE_.*(LAPLACIAN|LUMP|SKIN_ROUGHNESS|ASYMMETRY|SYMMETRY|MELT)|FACE_LANDMARK_ASYMMETRY|FACE_DINO_STRUCTURE_MISMATCH"
)
_BODY_STRUCTURE = re.compile(r"(^|_)BODY_STRUCTURE_MISMATCH$")
_ANATOMY_SUSPECT = re.compile(r"WEBBED_UPPER_THIGHS|WEBBED_ARMPITS|FUSED_|HAND_.*(WARN|SUSPECT|MITTEN)")
_DOWNSTREAM = [
    (re.compile(r"WORLD_?GRID|CHECKERBOARD_FALLBACK|UNCOMPILED"), "material fallback (WorldGrid / uncompiled shader)"),
    (re.compile(r"UV_SEAM|SEAM_NORMAL|NORMAL_MAP_NOT_NON_COLOR|INSIDE_OUT_NORMALS|FACE_WINDING|FACING_INWARDS|BLANK_FLAT_NORMAL"),
     "normal / UV-seam / winding bug"),
    (re.compile(r"GUTTER|MIP_BLEED"), "UV mip gutter < 4 px"),
    (re.compile(r"COLLIDER|FROZEN_RIGID_CLOTH"), "collider capsule inflation / frozen cloth sim"),
    (re.compile(r"FLOATING_GAP|HOVER|GARMENT_.*(GAP|FLOATING|LAMPSHADE|SHRINKWRAP)|UPPER_CLEARANCE"), "garment floating / drape / fit issue (re-conform)"),
    (re.compile(r"POKE|CLIPP|PENETRAT"), "garment clipping / poke-through"),
    (re.compile(r"BAKED_SHADOW_MUD|BAKED_AO|_MUD"), "baked shadow mud in albedo (delight)"),
    (re.compile(r"SOLE_OFF_GROUND|METRIC_SCALE|NOT_FACING|FLOATING_TRASH|NON_MANIFOLD|DEGENERATE"),
     "transform / topology cleanup"),
    (re.compile(r"PINHOLE|SEAM_CRACK|SPIKE|NEEDLE|SKINNING_EXPLOSION|FROZEN_GPU|EMPTY_OR_INVISIBLE"),
     "engine render / skinning bug"),
    (re.compile(r"ALBEDO|BASECOLOR|ROUGHNESS|TEXEL|LUMEN|TILE|UNPAINTED_TEXTURE"), "PBR texture authoring"),
    (re.compile(r"EXPECTED_\w+_MISSING"), "feature only painted on (add real emission / glass / separate parts)"),
]


def _classify(token: str) -> tuple[str, str]:
    for rx, why in _UP_HARD:
        if rx.search(token):
            return "upstream_hard", why
    if _FACE_CAMO.search(token):
        return "face_camo", "3D face relief disagrees with 2D portrait (texture camouflaging flat/lumpy geometry)"
    if _FACE_GEOM.search(token):
        return "face_geom", "face geometry lumpiness / asymmetry"
    if _BODY_STRUCTURE.search(token):
        return "body_structure", "full-body 3D silhouette/structure mismatches 2D concept"
    if _ANATOMY_SUSPECT.search(token):
        return "anatomy_suspect", "fused / webbed anatomy"
    for rx, why in _DOWNSTREAM:
        if rx.search(token):
            return "downstream", why
    return "downstream", "unclassified FAIL flag (treat as downstream bug: fix programmatically, re-run gates)"


def route_failures(
    tier1_flags: Iterable[Any],
    tier2_flags: Iterable[Any],
    critic_verdict: dict[str, Any] | None,
    tier1_warnings: Iterable[Any] = (),
    tier2_warnings: Iterable[Any] = (),
    critic_min_confidence: float = 0.4,
) -> dict[str, Any]:
    """Pure routing function. FAIL-level flags drive routing; WARN-level face/anatomy tokens are
    'upstream suspects' that need a blind critic. Upstream generative collapse ALWAYS dominates."""
    reasons: list[str] = []
    up_hard: list[str] = []
    suspects: list[str] = []
    downstream: list[str] = []

    fails = list(dict.fromkeys([("tier1", leading_token(f)) for f in tier1_flags] + [("tier2", leading_token(f)) for f in tier2_flags]))
    warns = list(dict.fromkeys([("tier1", leading_token(f)) for f in tier1_warnings] + [("tier2", leading_token(f)) for f in tier2_warnings]))

    camo_fail = camo_any = False
    face_geom_any: list[str] = []
    face_geom_fails: set[str] = set()
    for level, items in (("FAIL", fails), ("WARN", warns)):
        for tier, tok in items:
            if not tok:
                continue
            cls, why = _classify(tok)
            tag = f"{tier} {level} {tok}: {why}"
            if cls == "upstream_hard":
                (up_hard if level == "FAIL" else suspects).append(tag)
            elif cls == "face_camo":
                camo_any = True
                camo_fail = camo_fail or level == "FAIL"
                (up_hard if level == "FAIL" else suspects).append(tag)
            elif cls == "face_geom":
                face_geom_any.append(tok)
                if level == "FAIL":
                    face_geom_fails.add(tok)
                    up_hard.append(tag)
                else:
                    suspects.append(tag)
            elif cls == "body_structure":
                (up_hard if level == "FAIL" else suspects).append(tag)
            elif cls == "anatomy_suspect":
                (up_hard if level == "FAIL" else suspects).append(tag)
            elif level == "FAIL":
                downstream.append(tag)

    if camo_any and face_geom_any and (camo_fail or bool(face_geom_fails)):
        up_hard.append(f"face_laplacian/asymmetry ({', '.join(sorted(set(face_geom_any)))}) + "
                       "FACE_NORMAL_RELIEF_CAMOUFLAGE: lumpy geometry hidden under projected albedo")
    # Corroborated multi-signal Tier-1 face geometry collapse (e.g. skin lumpiness + 3D mirror asymmetry)
    has_lump_fail = any("LUMP" in t or "LAPLACIAN" in t or "ROUGHNESS" in t for t in face_geom_fails)
    has_asym_fail = any("ASYM" in t or "MIRROR" in t for t in face_geom_fails)
    if has_lump_fail and has_asym_fail:
        up_hard.append(
            f"corroborated multi-signal Tier-1 face collapse ({', '.join(sorted(face_geom_fails))}): "
            "simultaneous skin lumpiness and 3D facial asymmetry"
        )

    critic_summary = None
    critic_low_conf = False
    critic_conf = 0.0
    if critic_verdict is not None:
        ship = critic_verdict.get("player_ship_verdict")
        try:
            conf = float(critic_verdict.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        critic_conf = conf
        face_v = (critic_verdict.get("face_appeal_and_anatomy") or {}).get("verdict")
        garm = critic_verdict.get("garment_contact_and_drape") or {}
        ref_v = (critic_verdict.get("reference_fidelity") or {}).get("verdict")
        critic_low_conf = (not math.isfinite(conf)) or (conf < critic_min_confidence)
        critic_summary = {"player_ship_verdict": ship, "confidence": conf if math.isfinite(conf) else None,
                          "face": face_v, "garment": garm.get("verdict"), "reference": ref_v,
                          "below_min_confidence": critic_low_conf}
        if critic_low_conf:
            suspects.append(
                f"tier3 critic {ship} at low confidence {conf:.2f} < critic_min_confidence {critic_min_confidence:.2f}"
            )
            if face_v == "REJECT":
                suspects.append("tier3 critic face_appeal_and_anatomy REJECT (low confidence)")
        else:
            if ship == ROUTE_UP:
                up_hard.append(f"tier3 critic REJECT_UPSTREAM_REROLL (confidence {conf:.2f}; face {face_v}, reference {ref_v})")
            if face_v == "REJECT":
                if any(not s.startswith("tier3") for s in suspects):
                    up_hard.append("tier3 critic face REJECT corroborated by Tier-1/2 face/anatomy suspects")
                else:
                    suspects.append("tier3 critic face_appeal_and_anatomy REJECT")
            if ship == ROUTE_DOWN:
                downstream.append(f"tier3 critic FIX_DOWNSTREAM (confidence {conf:.2f})")
            if garm.get("verdict") == "REJECT":
                items = (garm.get("floating_or_hovering_gaps", []) + garm.get("clipping", [])
                         + garm.get("rigid_lampshade_artifacts", []))
                downstream.append("tier3 critic garment REJECT: " + "; ".join(items[:4]))
            if ref_v == "REJECT" and ship != ROUTE_UP:
                downstream.append("tier3 critic reference REJECT: "
                                  + str((critic_verdict.get("reference_fidelity") or {}).get("biggest_deviation", "")))

    unresolved = [s for s in suspects if not s.startswith("tier3")] if (critic_verdict is None or critic_low_conf) else []

    if up_hard:
        route = ROUTE_UP
        reasons = ["UPSTREAM GENERATIVE COLLAPSE (dominates all downstream fixes):"] + up_hard
        if downstream:
            reasons.append(f"(ignored {len(downstream)} downstream item(s) - do not polish a collapsed mesh)")
    elif downstream:
        route = ROUTE_DOWN
        reasons = downstream
    elif (
        critic_verdict is not None
        and not critic_low_conf
        and critic_verdict.get("player_ship_verdict") == ROUTE_SHIP
        and not unresolved
    ):
        route = ROUTE_SHIP
        reasons = ["no FAIL-level Tier-1/2 flags", "blind critic SHIP"]
    else:
        route = ROUTE_ESCALATE
        reasons = []
        if unresolved:
            reasons.append(f"{len(unresolved)} unresolved upstream suspect(s) need a Tier-3 blind critic")
        if critic_verdict is None:
            reasons.append("NOT FINAL: no Tier-3 blind critic verdict - builder agent may not self-certify SHIP")
        elif critic_low_conf:
            reasons.append(
                f"NOT FINAL: critic confidence {critic_conf:.2f} < critic_min_confidence ({critic_min_confidence:.2f}) "
                f"- verdict ({critic_verdict.get('player_ship_verdict')}) is non-final"
            )
        elif critic_verdict.get("player_ship_verdict") != ROUTE_SHIP:
            reasons.append(f"critic did not clear SHIP ({critic_verdict.get('player_ship_verdict')})")

    needs_critic = (route == ROUTE_ESCALATE) or (route != ROUTE_UP and (critic_verdict is None or critic_low_conf))
    final = route in (ROUTE_UP, ROUTE_DOWN, ROUTE_SHIP)
    return {
        "route": route,
        "final": bool(final),
        "reasons": reasons,
        "upstream_hard": up_hard,
        "upstream_suspects": suspects,
        "downstream": downstream,
        "critic": critic_summary,
        "needs_blind_critic": bool(needs_critic or (route != ROUTE_UP and unresolved)),
        "next_action": NEXT_ACTION[route],
    }


def apply_fix_iteration_gate(
    decision: dict[str, Any],
    state_path: Path | None,
    max_fix_iterations: int = 2,
) -> dict[str, Any]:
    """Deterministic 'Stop Polishing Garbage' iteration cap backed by a JSON state file."""
    if state_path is None:
        return decision
    state: dict[str, Any] = {"downstream_fix_iterations": 0, "history": []}
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass
    raw_prev = state.get("downstream_fix_iterations", 0)
    try:
        prev_iters = max(0, int(raw_prev)) if not isinstance(raw_prev, bool) else 0
    except (TypeError, ValueError):
        prev_iters = 0
    state["downstream_fix_iterations"] = prev_iters
    if not isinstance(state.get("history"), list):
        state["history"] = []
    route = decision["route"]
    if route == ROUTE_DOWN:
        cur_iters = prev_iters + 1
        state["downstream_fix_iterations"] = cur_iters
        state["history"].append({"iteration": cur_iters, "downstream": list(decision.get("downstream", []))})
        decision["fix_iteration"] = cur_iters
        decision["max_fix_iterations"] = max_fix_iterations
        if cur_iters > max_fix_iterations:
            decision["route"] = ROUTE_UP
            decision["final"] = True
            decision["needs_blind_critic"] = False
            decision["reasons"] = [
                f"MAX FIX ITERATIONS EXCEEDED ({cur_iters} > {max_fix_iterations}): "
                "Stop Polishing Garbage gate tripped - escalate upstream instead of another downstream patch."
            ] + list(decision.get("reasons", []))
            decision["next_action"] = NEXT_ACTION[ROUTE_UP]
            decision["iteration_cap_tripped"] = True
    elif route == ROUTE_SHIP:
        state["downstream_fix_iterations"] = 0
        decision["fix_iteration"] = 0
        decision["max_fix_iterations"] = max_fix_iterations
    else:
        decision["fix_iteration"] = prev_iters
        decision["max_fix_iterations"] = max_fix_iterations
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, allow_nan=False), encoding="utf-8")
    return decision


def collect_report_flags(report: Any) -> tuple[list[str], list[str]]:
    """Recursively collect FAIL ('flags'/'failure_code') and WARN ('warnings'/'warns') entries from any report JSON."""
    fails: list[str] = []
    warns: list[str] = []

    def walk(o: Any, enc_fails: frozenset[str], enc_warns: frozenset[str]) -> None:
        if isinstance(o, dict):
            local_fails: set[str] = set()
            local_warns: set[str] = set()
            for k, v in o.items():
                kl = k.lower()
                if kl in ("flags", "fail_flags", "failures") and isinstance(v, list):
                    for e in v:
                        tok = leading_token(e)
                        if not tok:
                            continue
                        sev = str(e.get("severity", "FAIL")).upper() if isinstance(e, dict) else "FAIL"
                        if sev.startswith("WARN"):
                            warns.append(tok)
                            local_warns.add(tok)
                        else:
                            fails.append(tok)
                            local_fails.add(tok)
                elif kl in ("warnings", "warns", "warn_flags") and isinstance(v, list):
                    for e in v:
                        tok = leading_token(e)
                        if tok:
                            warns.append(tok)
                            local_warns.add(tok)

            cur_fails = enc_fails | local_fails
            cur_warns = enc_warns | local_warns
            dict_passed = o.get("passed") is True or o.get("Passed") is True

            for k, v in o.items():
                kl = k.lower()
                if kl in ("flags", "fail_flags", "failures", "warnings", "warns", "warn_flags"):
                    continue
                elif kl in ("failure_code", "failurecode") and isinstance(v, str) and v.strip():
                    if dict_passed:
                        continue
                    tok = leading_token(v)
                    if tok and tok not in ("NONE", "OK", "PASS"):
                        if tok in cur_warns and tok not in cur_fails:
                            warns.append(tok)
                        else:
                            fails.append(tok)
                elif kl in ("failure_codes", "failurecodes") and isinstance(v, list):
                    if dict_passed:
                        continue
                    for e in v:
                        if isinstance(e, str) and e.strip():
                            tok = leading_token(e)
                            if tok and tok not in ("NONE", "OK", "PASS"):
                                if tok in cur_warns and tok not in cur_fails:
                                    warns.append(tok)
                                else:
                                    fails.append(tok)
                        elif isinstance(e, dict):
                            if e.get("passed") is True or e.get("Passed") is True:
                                continue
                            tok = leading_token(e)
                            if tok and tok not in ("NONE", "OK", "PASS"):
                                sev = str(e.get("severity", "FAIL")).upper()
                                if sev.startswith("WARN") or (tok in cur_warns and tok not in cur_fails):
                                    warns.append(tok)
                                else:
                                    fails.append(tok)
                else:
                    walk(v, cur_fails, cur_warns)
        elif isinstance(o, list):
            for e in o:
                walk(e, enc_fails, enc_warns)

    walk(report, frozenset(), frozenset())
    return list(dict.fromkeys(f for f in fails if f)), list(dict.fromkeys(w for w in warns if w))


# ---------------------------------------------------------------------------------------------
# Neutral optics digest (flags + key floats; no paths, names, history)
# ---------------------------------------------------------------------------------------------
_SLOT_RE = re.compile(r"^SLOT_.+?_((?:NORMAL_MAP_NOT_NON_COLOR|HEAVY_BLACK_TEXELS|ALBEDO_TOO_BRIGHT_FOR_LUMEN|"
                      r"FLAT_DUMMY_ROUGHNESS|MISSING_ROUGHNESS_TEXTURE|BLANK_FLAT_NORMAL_MAP))$")
_BANNED_KEY_PARTS = {"path", "paths", "file", "files", "dir", "url", "urls", "name", "names", "version", "date",
                     "time", "timestamp", "elapsed", "request", "seed", "hash", "id", "uuid", "iter", "iteration",
                     "attempt", "revision", "slug", "asset", "input", "output", "sheet"}
_SAFE_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def sanitize_flag_token(token: str) -> str | None:
    token = leading_token(token)
    m = _SLOT_RE.match(token)
    if m:
        return f"SLOT_*_{m.group(1)}"
    if token.startswith("SLOT_"):
        return "SLOT_*_MATERIAL_ISSUE"
    if not re.fullmatch(r"[A-Z0-9_]{3,80}", token):
        return None
    return token


def _safe_key(k: str) -> bool:
    return bool(_SAFE_KEY.match(k)) and not (set(k.split("_")) & _BANNED_KEY_PARTS)


def build_optics_digest(reports: list[Any]) -> dict[str, Any]:
    fails: set[str] = set()
    warns: set[str] = set()
    metrics: dict[str, float] = {}
    statuses: list[str] = []
    for rep in reports:
        f, w = collect_report_flags(rep)
        fails.update(t for t in (sanitize_flag_token(x) for x in f) if t)
        warns.update(t for t in (sanitize_flag_token(x) for x in w) if t)
        if not isinstance(rep, dict):
            continue
        st = rep.get("status")
        if isinstance(st, str) and st.upper() in ("PASS", "WARN", "FAIL"):
            statuses.append(st.upper())
        for k, v in rep.items():
            if not isinstance(k, str) or not _safe_key(k):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                metrics.setdefault(k, round(float(v), 4))
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if (
                        isinstance(k2, str)
                        and _safe_key(k2)
                        and isinstance(v2, (int, float))
                        and not isinstance(v2, bool)
                        and math.isfinite(v2)
                    ):
                        metrics.setdefault(f"{k}.{k2}", round(float(v2), 4))
    worst = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else ("PASS" if statuses else "UNKNOWN"))
    return {"overall_status": worst, "fail_flags": sorted(fails), "warn_flags": sorted(warns),
            "metrics": dict(sorted(metrics.items()))}


# ---------------------------------------------------------------------------------------------
# Packet builder
# ---------------------------------------------------------------------------------------------
_BRIEF_LEAK_PATTERNS = [
    (re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|[\\/][\w.-]+[\\/]"), "file path"),
    (re.compile(r"\.(png|jpe?g|glb|gltf|fbx|obj|json|py|uasset|blend)\b", re.I), "file extension"),
    (re.compile(r"\bv\d+(\.\d+)*\b|_v\d+\b|\bversion\b|\brev(ision)?\s*\d", re.I), "version marker"),
    (re.compile(r"\b(19|20)\d{2}[-_/.]\d{1,2}[-_/.]\d{1,2}\b"), "date"),
    (re.compile(r"\b(attempt|iteration|retry|re-?run|fix(ed)?|patch(ed)?|previous|prior|again|regenerat\w*|"
                r"tripo|hunyuan|meshy|rodin|pixal3d|blender|unreal)\b", re.I), "fix-history / pipeline hint"),
]


def brief_leaks(brief: str) -> list[str]:
    return [f"{label}: '{m.group(0)}'" for rx, label in _BRIEF_LEAK_PATTERNS for m in [rx.search(brief)] if m]


def _row_mode(arr: np.ndarray, y: int) -> tuple[np.ndarray, float]:
    r = arr[y].reshape(-1, arr.shape[-1])
    vals, counts = np.unique(r, axis=0, return_counts=True)
    i = int(counts.argmax())
    return vals[i], counts[i] / len(r)


def detect_status_header_px(arr: np.ndarray, max_frac: float = 0.18) -> int:
    """Height of a burned-in top status/header band (flat solid colour + sparse text) or 0.

    QA strips often stamp 'GATE 1 MESH QA: FAIL | FLAGS: 2' across the top - a verdict leak that
    anchors the critic. The band is the run of rows whose dominant colour equals row 0's dominant
    colour, which must END (colour changes to the next band) within `max_frac` of the height and
    contain at least one text row.
    """
    h = arr.shape[0]
    if h < 16:
        return 0
    cap = max(1, int(h * max_frac))
    base, cov0 = _row_mode(arr, 0)
    if cov0 < 0.75:
        return 0
    has_text = cov0 < 0.985
    for y in range(1, min(cap + 1, h)):
        m, cov = _row_mode(arr, y)
        if np.abs(m.astype(int) - base.astype(int)).max() > 4:
            return y if (has_text and y >= 8) else 0
        if cov < 0.45:
            return 0  # not a flat band (photo / render content) -> leave untouched
        if cov < 0.985:
            has_text = True
    return 0


def detect_status_footer_px(arr: np.ndarray, max_frac: float = 0.18) -> int:
    """Height of a burned-in bottom status/verdict footer band (flat solid colour + sparse text) or 0.

    Symmetric counterpart to detect_status_header_px() that scans upward from row `h - 1` to strip
    bottom verdict footers stamped by AgentDataOptics C++ diagnostic contact sheets.
    """
    h = arr.shape[0]
    if h < 16:
        return 0
    cap = max(1, int(h * max_frac))
    base, cov0 = _row_mode(arr, h - 1)
    if cov0 < 0.75:
        return 0
    has_text = cov0 < 0.985
    for offset in range(1, min(cap + 1, h)):
        y = h - 1 - offset
        m, cov = _row_mode(arr, y)
        if np.abs(m.astype(int) - base.astype(int)).max() > 4:
            return offset if (has_text and offset >= 8) else 0
        if cov < 0.45:
            return 0  # not a flat band (photo / render content) -> leave untouched
        if cov < 0.985:
            has_text = True
    return 0


def _mask_learned_face_verdict_badge(arr: np.ndarray, src: Path) -> bool:
    """Dynamically mask top score headers and bottom verdict/flag overlays on 3-panel learned face strips.

    Works regardless of filename (detects ~3:1 aspect ratio + 2px grey panel dividers) and regardless of how
    many FAIL/WARN rows stack upward from the bottom of Panel 3. Clean unannotated strips are left untouched.
    """
    h, w = arr.shape[:2]
    if h < 256 or abs(w - 3 * h) > max(6, int(0.02 * w)):
        return False
    pw = w // 3

    def _has_div(cx: int) -> bool:
        for dx in (0, -1, 1):
            x0 = max(0, min(w - 2, cx + dx - 1))
            if float(np.mean(np.abs(arr[:, x0:x0 + 2].astype(int) - 90).max(axis=-1) <= 3)) >= 0.90:
                return True
        return False

    if not ((_has_div(pw) and _has_div(2 * pw)) or ("learned_face" in src.name.lower())):
        return False

    s = h / 512.0
    x_l0, x_l1 = max(0, int(3 * s)), max(1, int(7 * s))
    x_b0, x_b1 = x_l1, max(x_l1 + 1, int(10 * s))
    x_t0, x_t1 = max(x_b1, int(10 * s)), min(pw, int(120 * s))
    gap_tol = max(12, int(round(14 * s)))
    pad = max(4, int(round(6 * s)))
    neutral = (32, 32, 32)
    masked = False

    for pi in range(3):
        px0 = pi * pw
        px1 = w if pi == 2 else (pi + 1) * pw
        # Keep the 2px vertical dividers between panels intact when painting neutral grey
        fill_x0 = px0 + (1 if pi > 0 else 0)
        fill_x1 = px1 - (1 if pi < 2 else 0)
        pan = arr[:, px0:px1]
        lum = pan.astype(np.float32).mean(axis=-1)
        left_lum = lum[:, x_l0:x_l1].mean(axis=1)
        box_lum = lum[:, x_b0:x_b1].mean(axis=1)
        box_edge = (left_lum > 15.0) & (box_lum / np.maximum(left_lum, 1.0) < 0.55)

        # Top score / header overlay rows (y in 0..135*s)
        top_cap = min(h, int(round(135 * s)))
        tz = pan[:top_cap, x_t0:min(pan.shape[1], int(65 * s))]
        bright_txt = (
            (tz[:, :, 0] > 165) & (tz[:, :, 1] > 165) & (tz[:, :, 2] > 165)
            & ((tz.max(axis=-1).astype(int) - tz.min(axis=-1).astype(int)) <= 35)
        ).any(axis=1)
        top_hit = box_edge[:top_cap] | ((box_lum[:top_cap] <= 95.0) & bright_txt)
        first_top = np.where(top_hit[:min(top_cap, int(round(28 * s)))])[0]
        top_y1 = 0
        if len(first_top):
            last_y = int(first_top[0])
            gap = 0
            for y in range(last_y, top_cap):
                if top_hit[y]:
                    last_y = y
                    gap = 0
                else:
                    gap += 1
                    if gap > gap_tol:
                        break
            top_y1 = min(h, last_y + pad)
            arr[:top_y1, fill_x0:fill_x1] = neutral
            masked = True

        # Bottom verdict + dynamic FAIL/WARN list block in Panel 3
        if pi == 2:
            bot_min_cap = max(top_y1, int(round(150 * s)))
            bz = pan[bot_min_cap:, x_t0:min(pan.shape[1], x_t1)]
            red = (bz[:, :, 0] > 180) & (bz[:, :, 1] < 95) & (bz[:, :, 2] < 95)
            yel = (bz[:, :, 0] > 180) & (bz[:, :, 1] > 140) & (bz[:, :, 2] < 65)
            grn = (bz[:, :, 0] > 45) & (bz[:, :, 0] < 115) & (bz[:, :, 1] > 170) & (bz[:, :, 2] > 45) & (bz[:, :, 2] < 115)
            col_txt = (red | yel | grn).any(axis=1)
            bot_hit = box_edge[bot_min_cap:] | ((box_lum[bot_min_cap:] <= 95.0) & col_txt)
            n_b = len(bot_hit)
            tail_start = max(0, n_b - int(round(45 * s)))
            tail = np.where(bot_hit[tail_start:])[0]
            if len(tail):
                start_idx = tail_start + int(tail[-1])
                first_idx = start_idx
                gap = 0
                for idx in range(start_idx, -1, -1):
                    if bot_hit[idx]:
                        first_idx = idx
                        gap = 0
                    else:
                        gap += 1
                        if gap > gap_tol:
                            break
                bot_y0 = max(top_y1, bot_min_cap + first_idx - pad)
                arr[bot_y0:, fill_x0:fill_x1] = neutral
                masked = True
    return masked


def sanitize_image(src: Path, dst: Path, crop_header: bool) -> dict[str, Any]:
    effective_src = src
    used_clean_sibling = False
    if crop_header and not src.stem.lower().endswith("_clean") and "learned_face_strip" in src.stem.lower():
        cand_clean = src.with_name(f"{src.stem}_clean{src.suffix}")
        if cand_clean.is_file():
            effective_src = cand_clean
            used_clean_sibling = True
    with Image.open(effective_src) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
            im_rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            im_rgb = im.convert("RGB")
    arr = np.asarray(im_rgb).copy()
    src_w, src_h = im_rgb.size
    badge_masked = (
        _mask_learned_face_verdict_badge(arr, effective_src)
        if (crop_header and not used_clean_sibling) else False
    )
    header = detect_status_header_px(arr) if crop_header else 0
    footer = detect_status_footer_px(arr) if crop_header else 0
    if header or footer:
        end_y = arr.shape[0] - footer if footer else arr.shape[0]
        if end_y > header:
            arr = arr[header:end_y]
    clean = Image.fromarray(np.ascontiguousarray(arr), "RGB")  # brand-new image: zero text/EXIF/ICC metadata
    scale = 1.0
    long_side = max(clean.size)
    if long_side > MAX_LONG_SIDE_PX:
        scale = MAX_LONG_SIDE_PX / long_side
        clean = clean.resize((max(1, round(clean.width * scale)), max(1, round(clean.height * scale))),
                             Image.Resampling.LANCZOS)
    clean.save(dst, format="PNG", optimize=False)
    return {
        "source_size": [src_w, src_h],
        "used_clean_sibling": used_clean_sibling,
        "header_cropped_px": header,
        "footer_cropped_px": footer,
        "verdict_badge_masked": badge_masked,
        "downscale": round(scale, 4),
        "size": list(clean.size),
    }


def _png_has_text_chunks(path: Path) -> list[str]:
    data = path.read_bytes()
    found = []
    pos = 8
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos:pos + 4], "big")
        ctype = data[pos + 4:pos + 8].decode("latin-1")
        if ctype in ("tEXt", "zTXt", "iTXt", "eXIf", "iCCP", "tIME"):
            found.append(ctype)
        pos += 12 + length
    return found


_GENERIC_STEMS = frozenset({
    "front", "side", "back", "face", "hand", "hands", "body", "head", "ref", "concept",
    "panel", "strip", "mesh", "garment", "left", "right", "render", "view", "views",
    "image", "images", "input", "output", "clean", "model", "asset", "sheet", "color",
    "normal", "clay", "matcap", "skin", "dress", "shirt", "outfit", "skirt", "collar",
    "report", "summary", "verdict", "brief", "prompt", "schema", "manifest", "digest",
})


def forbidden_terms_for(paths: list[Path], shared_root: Path | None = None) -> set[str]:
    """Original stems + slug-like parent folders (+ generator names). Folders that are also ancestors of
    `shared_root` (the chosen out-dir) are excluded - they identify the workspace, not the asset.
    Short (< 4 chars) and generic visual-domain stems are excluded to prevent false-positive leaks."""
    shared = {x.lower() for x in shared_root.resolve().parts} if shared_root else set()
    terms: set[str] = set(GENERATOR_TERMS) | {"qa_"}
    for p in paths:
        stem = p.stem.lower()
        if len(stem) >= 4 and stem not in _GENERIC_STEMS:
            terms.add(stem)
        for part in p.resolve().parent.parts[-4:]:
            pl = part.lower()
            if pl not in shared and pl not in _GENERIC_STEMS and re.search(r"[_\d]", pl) and len(pl) >= 4:
                terms.add(pl)
    return {t for t in terms if t}


def _static_prompt_lines() -> set[str]:
    lines: set[str] = set()
    for inc in (False, True):
        for ln in render_prompt("", [], inc).splitlines():
            lines.add(ln)
    lines.discard('- **Art brief:** ""')
    return lines


def _dynamic_scan_text(f: Path, raw_text: str, static_prompt: set[str]) -> str:
    """Return only dynamic packet text to scan against forbidden terms, avoiding static schema/prompt boilerplate."""
    name = f.name
    if name == "verdict_schema.json":
        try:
            if json.loads(raw_text, parse_constant=_reject_nan_constant) == VERDICT_SCHEMA:
                return ""
        except Exception:
            pass
        return raw_text
    if name == "prompt.md":
        dyn = [ln for ln in raw_text.splitlines() if ln not in static_prompt]
        return "\n".join(dyn)
    if name == "packet_manifest.json":
        try:
            obj = json.loads(raw_text, parse_constant=_reject_nan_constant)
            if isinstance(obj, dict):
                return "\n".join(s for _, s in _iter_strings(obj))
        except Exception:
            pass
        return raw_text
    if name == "optics_digest.json":
        try:
            obj = json.loads(raw_text, parse_constant=_reject_nan_constant)
            if isinstance(obj, dict):
                parts = [s for _, s in _iter_strings(obj)]
                if isinstance(obj.get("metrics"), dict):
                    parts.extend(str(k) for k in obj["metrics"].keys())
                return "\n".join(parts)
        except Exception:
            pass
        return raw_text
    return raw_text


def scan_packet_for_leaks(packet: Path, forbidden: set[str]) -> list[str]:
    leaks: list[str] = []
    path_rx = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|(?<![\w])/(?:Users|home|Game|tmp)/", re.I)
    date_rx = re.compile(r"\b(19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")
    static_prompt = _static_prompt_lines()
    for f in sorted(packet.iterdir()):
        if f.suffix.lower() == ".png":
            for chunk in _png_has_text_chunks(f):
                leaks.append(f"{f.name}: PNG metadata chunk {chunk}")
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        dyn_text = _dynamic_scan_text(f, text, static_prompt)
        low = dyn_text.lower()
        for t in sorted(forbidden):
            if t in low:
                leaks.append(f"{f.name}: contains forbidden term '{t}'")
        if path_rx.search(dyn_text):
            leaks.append(f"{f.name}: contains a filesystem path")
        if date_rx.search(dyn_text):
            leaks.append(f"{f.name}: contains a date")
    for f in packet.iterdir():
        if not re.fullmatch(r"(ref_concept|panel_[A-D])\.png|prompt\.md|brief\.txt|verdict_schema\.json|"
                            r"packet_manifest\.json|optics_digest\.json", f.name):
            leaks.append(f"unexpected file in packet: {f.name}")
    return leaks


def render_prompt(brief: str, panels: list[dict[str, Any]], include_digest: bool) -> str:
    panel_lines = "\n".join(f"- `{p['file']}` — {p['description']}" for p in panels)
    digest_line = (
        "- `optics_digest.json` — automated numeric measurements. Judge the PIXELS FIRST; consult the numbers only "
        "afterwards to confirm or question what you saw. Never pass something you can see is broken because a "
        "number says PASS.\n" if include_digest else ""
    )
    skeleton = {
        "what_shouldnt_be_there": [{"panel": "panel_A", "region": "<view / body region>",
                                    "defect": "<concrete visual description>", "severity": "minor|major|critical"}],
        "face_appeal_and_anatomy": {"verdict": "PASS|REJECT|N/A", "observations": {
            k: "<specific observation>" for k in ("eyes", "nose", "mouth", "cheeks", "jawline", "skin_lumpiness")}},
        "garment_contact_and_drape": {"verdict": "PASS|REJECT|N/A", "floating_or_hovering_gaps": ["<where + how big>"],
                                      "clipping": [], "rigid_lampshade_artifacts": [],
                                      "observations": "<specific observation>"},
        "reference_fidelity": {"verdict": "PASS|REJECT", "biggest_deviation": "<biggest difference vs ref_concept>"},
        "player_ship_verdict": "SHIP|FIX_DOWNSTREAM|REJECT_UPSTREAM_REROLL",
        "confidence": 0.0,
    }
    return f"""# Blind Visual Critic — Independent Review

You are a **skeptical first-time viewer**. You have never seen this asset, you were not involved in making it, and
you know nothing about how it was produced. Your only job is to find what is wrong — not to reassure anyone.

## Inputs (this folder only)

- **Art brief:** "{brief}"
- `ref_concept.png` — the approved 2D concept the 3D asset must match.
{panel_lines}
{digest_line}
Open and look at every image at full resolution before writing anything. **Do not open, list or search any other
file or folder, and do not look for context about this asset anywhere else.**

## Procedure (in this order)

1. **Pass 1 — naive whole-frame scan FIRST (`what_shouldnt_be_there`).** Before judging the intended features,
   scan every panel edge to edge for anything that should not exist:
   - wrong part counts or proportions (extra/missing/fused fingers, a third chest lump, melted or doubled features);
   - lumpy, blobby, pinched or asymmetric faces; collapsed eye sockets; wax/gargoyle skin;
   - garment **floating / hovering** off the body (background or shadow visible between cloth and skin at collar,
     shoulders, bust, upper back), skin **poking through** cloth, rigid **lampshade / cone** skirts or sleeves that
     ignore gravity, flat box shelves, tent-poles;
   - seams, cracks, holes, grey checkerboard or untextured patches, dark baked shadow smears, stray floating bits;
   - left/right deformation that does not make sense for the pose.
2. **Defects before praise.** Every observation must name the panel, the view/region, and a concrete visual
   description (what, where, roughly how big). Answers such as "looks fine", "looks good", "no issues", "OK" or
   "acceptable" without specifics are **invalid and will be rejected**. Use empty lists when a defect class is
   truly absent.
3. If a body part is not visible in any panel, use verdict `N/A` and write "not visible in any panel" — never guess.
4. Judge as a **player** would: is this face appealing and convincingly human? Does this outfit rest on the body
   the way real cloth would? Does the 3D asset look like `ref_concept.png`?
5. Choose `player_ship_verdict`:
   - `SHIP` — nothing a player would notice. (Not allowed if any section is REJECT or any defect is major/critical.)
   - `FIX_DOWNSTREAM` — the underlying shape and face are sound; problems are fit / material / texture / technical
     (floating gaps, clipping, checkerboard, seams, baked shadows, scale) that tooling can repair.
   - `REJECT_UPSTREAM_REROLL` — the generated shape itself is broken: melted / monstrous / asymmetric face, a
     different person than the concept, fused or missing fingers or limbs, lumpy anatomy, or a design that does not
     match the concept. Polishing will not save it.
6. `confidence` (0..1) reflects how clearly the panels show what you judged.

## Answer format

Reply with **only** one JSON object (no markdown fences, no commentary) that validates against
`verdict_schema.json`. Key order matters: fill `what_shouldnt_be_there` first. Skeleton:

```json
{json.dumps(skeleton, indent=2)}
```
"""


def build_packet(args: argparse.Namespace) -> int:
    brief = args.brief.strip()
    ref = Path(args.ref_image)
    strips = [Path(s) for s in (args.strip or [])]
    if len(strips) < 1:
        print("ERROR: at least 1 --strip panel is required (refusing to build/bill a packet with 0 render strips).",
              file=sys.stderr)
        return 2
    if len(strips) > MAX_PANELS:
        print(f"ERROR: {len(strips)} strips given; max {MAX_PANELS} focused panels (never a shrunken mega-grid).",
              file=sys.stderr)
        return 2
    missing = [str(p) for p in [ref, *strips] if not p.is_file()]
    if missing:
        print(f"ERROR: missing input image(s): {missing}", file=sys.stderr)
        return 2
    descs = list(args.panel_desc or [])
    leaks_brief = brief_leaks(brief)
    if leaks_brief:
        msg = f"brief contains context leaks: {leaks_brief}"
        if args.strict:
            print(f"ERROR (--strict): {msg}", file=sys.stderr)
            return 2
        print(f"WARNING: {msg}", file=sys.stderr)
    for i, pd_text in enumerate(descs):
        if pd_text and pd_text.strip():
            leaks_pd = brief_leaks(pd_text)
            if leaks_pd:
                msg = f"--panel-desc[{i}] contains context leaks: {leaks_pd}"
                if args.strict:
                    print(f"ERROR (--strict): {msg}", file=sys.stderr)
                    return 2
                print(f"WARNING: {msg}", file=sys.stderr)

    try:
        out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="critic_"))
        packet = out_dir / PACKET_DIRNAME
        if packet.exists():
            stale = [f for f in packet.iterdir() if not re.fullmatch(
                r"(ref_concept|panel_[A-D])\.png|prompt\.md|brief\.txt|verdict_schema\.json|packet_manifest\.json|"
                r"optics_digest\.json", f.name)]
            if stale:
                print(f"ERROR: {packet} contains non-packet files {[f.name for f in stale]}; refusing to clear.",
                      file=sys.stderr)
                return 2
            shutil.rmtree(packet)
        packet.mkdir(parents=True)

        crop = not args.keep_headers
        provenance: dict[str, Any] = {"created_utc": datetime.now(timezone.utc).isoformat(), "brief": brief,
                                      "ref_image": str(ref.resolve()), "panels": []}
        ref_info = sanitize_image(ref, packet / "ref_concept.png", crop_header=False)
        provenance["ref_info"] = ref_info
        panels: list[dict[str, Any]] = []
        hasher = hashlib.sha256((packet / "ref_concept.png").read_bytes())
        warnings: list[str] = []
        for i, sp in enumerate(strips):
            name = f"panel_{PANEL_LETTERS[i]}.png"
            info = sanitize_image(sp, packet / name, crop_header=crop)
            desc = descs[i] if i < len(descs) and descs[i].strip() else describe_panel(sp.name)
            hasher.update((packet / name).read_bytes())
            if info["downscale"] < 0.5:
                w = (f"{name}: source {info['source_size']} downscaled x{info['downscale']} - fine detail is starved; "
                     "crop to a focused ROI strip instead")
                warnings.append(w)
            panels.append({"file": name, "description": desc, "size": info["size"]})
            provenance["panels"].append({"neutral": name, "source": str(sp.resolve()), **info})
        packet_id = hasher.hexdigest()[:12]

        include_digest = bool(args.include_optics_digest and args.optics_summary)
        if args.optics_summary and not args.include_optics_digest:
            print("NOTE: --optics-summary given but --include-optics-digest is OFF (default) - critic judges pixels only.")
        if include_digest:
            reports = [
                json.loads(Path(p).read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
                for p in args.optics_summary
            ]
            (packet / "optics_digest.json").write_text(
                json.dumps(build_optics_digest(reports), indent=2, allow_nan=False), encoding="utf-8"
            )
            provenance["optics_summaries"] = [str(Path(p).resolve()) for p in args.optics_summary]

        (packet / "brief.txt").write_text(brief + "\n", encoding="utf-8")
        (packet / "verdict_schema.json").write_text(
            json.dumps(VERDICT_SCHEMA, indent=2, allow_nan=False), encoding="utf-8"
        )
        (packet / "prompt.md").write_text(render_prompt(brief, panels, include_digest), encoding="utf-8")
        manifest = {"packet_id": packet_id, "images": ["ref_concept.png"] + [p["file"] for p in panels],
                    "panels": panels, "optics_digest": include_digest}
        (packet / "packet_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
        )
        provenance["packet_id"] = packet_id
        provenance["warnings"] = warnings
        (out_dir / "blind_critic_provenance.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False), encoding="utf-8"
        )
    except (OSError, json.JSONDecodeError, ImportError, ValueError) as e:
        print(f"ERROR: failed to build blind critic packet ({type(e).__name__}: {e})", file=sys.stderr)
        return 2

    forbidden = forbidden_terms_for([ref, *strips] + [Path(p) for p in (args.optics_summary or [])], out_dir)
    leaks = scan_packet_for_leaks(packet, forbidden)
    if leaks:
        print("ERROR: context leak(s) detected in packet:\n  " + "\n  ".join(leaks), file=sys.stderr)
        return 2
    path_leaks = sorted(t for t in forbidden if t in str(packet.resolve()).lower())
    if path_leaks:
        msg = f"packet directory path itself reveals {path_leaks}; use a neutral --out-dir"
        if args.strict:
            print(f"ERROR (--strict): {msg}", file=sys.stderr)
            return 2
        warnings.append(msg)
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
        if args.strict and "starved" in w:
            return 2
    for p in panels:
        pinfo = next(x for x in provenance["panels"] if x["neutral"] == p["file"])
        if pinfo.get("header_cropped_px"):
            print(f"NOTE: {p['file']}: cropped {pinfo['header_cropped_px']}px burned-in status header (verdict leak).")
        if pinfo.get("footer_cropped_px"):
            print(f"NOTE: {p['file']}: cropped {pinfo['footer_cropped_px']}px burned-in status footer (verdict leak).")
        if pinfo.get("used_clean_sibling"):
            print(f"NOTE: {p['file']}: automatically loaded clean unannotated sibling strip.")
    print(f"Packet {packet_id} -> {packet.resolve()}  (provenance: {(out_dir / 'blind_critic_provenance.json').resolve()})")
    print("Leak scan: clean (no filenames, paths, dates, versions or PNG metadata).")

    if args.backend == "fal":
        return run_fal_backend(args, packet, manifest, out_dir)
    print_subagent_instruction(packet, manifest, out_dir)
    return 0


def subagent_prompt(packet: Path, manifest: dict[str, Any]) -> str:
    files = [packet / "prompt.md", packet / "verdict_schema.json"] + [packet / n for n in manifest["images"]]
    if manifest.get("optics_digest"):
        files.append(packet / "optics_digest.json")
    listing = "\n".join(f"  {f.resolve()}" for f in files)
    return ("You are a blind visual critic with no prior context. Read ONLY these files - do not open, list or "
            f"search anything else:\n{listing}\nFollow prompt.md exactly. Reply with ONLY the JSON verdict object.")


def print_subagent_instruction(packet: Path, manifest: dict[str, Any], out_dir: Path) -> None:
    reply = (out_dir / "critic_reply.json").resolve()
    print("\n=== Tier-3 Blind Critic: spawn a FRESH zero-history subagent (never the builder agent) ===")
    print('invoke_subagent(TypeName="research", Role="Blind Visual Critic", Prompt=<below>)  '
          "# no conversation history, no code, no fix narrative")
    print("--- PROMPT ---")
    print(subagent_prompt(packet, manifest))
    print("--- END PROMPT ---")
    print(f"Save the reply to {reply} then run:")
    print(f'  python scripts/blind_critic.py ingest --packet "{packet.resolve()}" --verdict "{reply}"')


# ---------------------------------------------------------------------------------------------
# fal.ai stateless backend (optional, paid; dry-run by default)
# ---------------------------------------------------------------------------------------------
def _parse_dotenv_fallback(path: Path) -> None:
    """Minimal stdlib KEY=VALUE parser when python-dotenv is not installed (override=False)."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        if not k or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            continue
        v = v.strip()
        if v and v[0] in ("'", '"'):
            q = v[0]
            end = -1
            i = 1
            while i < len(v):
                if q == '"' and v[i] == "\\" and i + 1 < len(v) and v[i + 1] in ('"', "\\"):
                    i += 2
                    continue
                if v[i] == q:
                    end = i
                    break
                i += 1
            if end != -1:
                rest = v[end + 1:].strip()
                if not rest or rest.startswith("#"):
                    v = v[1:end]
        elif re.search(r"\s#", v):
            v = re.split(r"\s+#", v, maxsplit=1)[0].rstrip()
        os.environ.setdefault(k, v)


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None
    cands = (
        Path.cwd() / ".env.local",
        Path.cwd() / ".env",
        PIPELINE_ROOT / ".env.local",
        PIPELINE_ROOT / ".env",
    )
    seen: set[Path] = set()
    for cand in cands:
        try:
            rcand = cand.resolve()
        except OSError:
            continue
        if rcand in seen or not cand.is_file():
            continue
        seen.add(rcand)
        if load_dotenv is not None:
            load_dotenv(cand, override=False)
        else:
            _parse_dotenv_fallback(cand)


def build_fal_request(packet: Path, manifest: dict[str, Any], model: str, image_urls: list[str]) -> dict[str, Any]:
    prompt = (packet / "prompt.md").read_text(encoding="utf-8")
    prompt += ("\n\nImages are attached in this order: " + ", ".join(manifest["images"]) + ".\n")
    if manifest.get("optics_digest"):
        prompt += "\n`optics_digest.json` contents:\n" + (packet / "optics_digest.json").read_text(encoding="utf-8")
    prompt += "\n`verdict_schema.json`:\n" + (packet / "verdict_schema.json").read_text(encoding="utf-8")
    return {
        "model": model,
        "system_prompt": ("You are an independent, skeptical visual critic with no prior context. List defects before "
                          "praise. Output only one JSON object matching the given schema."),
        "prompt": prompt,
        "image_urls": image_urls,
    }


def run_fal_backend(args: argparse.Namespace, packet: Path, manifest: dict[str, Any], out_dir: Path) -> int:
    try:
        _load_env()
        has_key = bool(os.getenv("FAL_KEY"))
        images = [packet / n for n in manifest["images"]]
        live = bool(args.yes_paid) and not args.dry_run
        placeholder = [f"<fal-upload:{p.name}>" for p in images]
        req = build_fal_request(packet, manifest, args.fal_model, placeholder)
        shown = dict(req, prompt=req["prompt"][:400] + f"... [{len(req['prompt'])} chars]")
        print(f"\n=== fal.ai stateless critic request ({args.fal_endpoint}) ===")
        print(f"FAL_KEY: {'Present' if has_key else 'Absent'} | model: {args.fal_model} | images: {len(images)} "
              "| cost: billed per token via fal/OpenRouter (typically cents)")
        print(json.dumps(shown, indent=2, allow_nan=False))
        if not live:
            print("DRY RUN: zero network calls made. Re-run with --backend fal --yes-paid (and without --dry-run) to send.")
            return 0
        if not has_key:
            print("ERROR: FAL_KEY is Absent.", file=sys.stderr)
            return 2
        import fal_client  # imported lazily so packet mode never needs it

        timeout = float(getattr(args, "timeout", 180.0))
        urls = [fal_client.upload_file(str(p)) for p in images]  # neutral filenames only
        req = build_fal_request(packet, manifest, args.fal_model, urls)
        result = fal_client.subscribe(args.fal_endpoint, arguments=req, client_timeout=timeout)
        (out_dir / "fal_critic_raw.json").write_text(
            json.dumps(result, indent=2, default=str, allow_nan=False), encoding="utf-8"
        )
        text = result.get("output") if isinstance(result, dict) else None
        if not isinstance(text, str):
            text = json.dumps(result, default=str, allow_nan=False)
        reply = out_dir / "critic_reply.json"
        reply.write_text(text, encoding="utf-8")
        return ingest_verdict(packet, reply, None)
    except Exception as e:
        print(f"ERROR: fal backend failed ({type(e).__name__}: {e})", file=sys.stderr)
        return 2


# ---------------------------------------------------------------------------------------------
# ingest / route CLIs
# ---------------------------------------------------------------------------------------------
def ingest_verdict(packet: Path, verdict_path: Path | str, out: Path | None) -> int:
    if not (packet / "packet_manifest.json").is_file() and (packet / PACKET_DIRNAME / "packet_manifest.json").is_file():
        packet = packet / PACKET_DIRNAME
    manifest_path = packet / "packet_manifest.json"
    if not manifest_path.is_file():
        print(f"ERROR: packet_manifest.json not found in {packet} (pass --packet <dir>/{PACKET_DIRNAME}).",
              file=sys.stderr)
        return 2
    try:
        raw = sys.stdin.read() if str(verdict_path) == "-" else Path(verdict_path).read_text(encoding="utf-8")
    except OSError as e:
        print(f"ERROR: cannot read verdict '{verdict_path}' ({e})", file=sys.stderr)
        return 2
    try:
        verdict = extract_json_object(raw)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"INVALID: reply is not valid JSON ({e})", file=sys.stderr)
        return 2
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
        if not isinstance(manifest, dict):
            raise ValueError("packet_manifest.json root is not an object")
    except (OSError, json.JSONDecodeError, ValueError) as e:
        print(f"ERROR: cannot read packet_manifest.json ({e})", file=sys.stderr)
        return 2
    errors, warnings = validate_verdict(verdict, manifest.get("images"))
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    if errors:
        print("INVALID verdict (re-ask a FRESH critic; do not edit the verdict yourself):\n  " + "\n  ".join(errors),
              file=sys.stderr)
        return 2
    verdict = {k: v for k, v in verdict.items() if not k.startswith("_")}
    verdict["_packet_id"] = manifest.get("packet_id")
    verdict["_validation_warnings"] = warnings
    out = out or packet.parent / "blind_critic_verdict.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(verdict, indent=2, allow_nan=False), encoding="utf-8")
    except (OSError, ValueError) as e:
        print(f"ERROR: cannot write verdict '{out}' ({e})", file=sys.stderr)
        return 2
    print(f"VALID verdict -> {out.resolve()}  player_ship_verdict={verdict['player_ship_verdict']} "
          f"confidence={verdict['confidence']}")
    return 0


def route_cli(args: argparse.Namespace) -> int:
    t1f: list[str] = []
    t1w: list[str] = []
    t2f: list[str] = []
    t2w: list[str] = []
    try:
        for p in (args.mesh_report or []) + (args.ue_report or []):
            f, w = collect_report_flags(json.loads(Path(p).read_text(encoding="utf-8"), parse_constant=_reject_nan_constant))
            t1f += f
            t1w += w
        for p in args.learned_report or []:
            f, w = collect_report_flags(json.loads(Path(p).read_text(encoding="utf-8"), parse_constant=_reject_nan_constant))
            t2f += f
            t2w += w
        verdict = None
        if args.verdict:
            verdict = extract_json_object(Path(args.verdict).read_text(encoding="utf-8"))
            errors, _ = validate_verdict(verdict)
            if errors:
                print("ERROR: verdict failed validation:\n  " + "\n  ".join(errors), file=sys.stderr)
                return 2
        decision = route_failures(t1f, t2f, verdict, t1w, t2w, critic_min_confidence=args.critic_min_confidence)
        out_path: Path | None = None
        if args.out:
            out_path = Path(args.out)
            if out_path.exists() and out_path.is_dir():
                raise IsADirectoryError(f"--out points to a directory: {out_path}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists():
                with out_path.open("r+b"):
                    pass
            else:
                with out_path.open("wb"):
                    pass
                out_path.unlink(missing_ok=True)
        state_path = Path(args.state_file) if getattr(args, "state_file", None) else None
        decision = apply_fix_iteration_gate(decision, state_path, max_fix_iterations=int(getattr(args, "max_fix_iterations", 2)))
        rendered = json.dumps(decision, indent=2, allow_nan=False)
        print(rendered)
        if out_path is not None:
            out_path.write_text(rendered, encoding="utf-8")
    except (OSError, json.JSONDecodeError, ImportError, ValueError) as e:
        print(f"ERROR: route failed ({type(e).__name__}: {e})", file=sys.stderr)
        return 2
    if decision["route"] == ROUTE_ESCALATE or (decision["route"] == ROUTE_SHIP and not decision["final"]):
        return EXIT_NOT_FINAL
    return ROUTE_EXIT[decision["route"]]


# ---------------------------------------------------------------------------------------------
# Self test
# ---------------------------------------------------------------------------------------------
def _sample_verdict(**over: Any) -> dict[str, Any]:
    v = {
        "what_shouldnt_be_there": [{"panel": "panel_A", "region": "collar, oblique view",
                                    "defect": "dark sliver of background visible between neckline and skin",
                                    "severity": "major"}],
        "face_appeal_and_anatomy": {"verdict": "PASS", "observations": {
            "eyes": "both irises centred, lids symmetric, sockets have depth",
            "nose": "straight bridge, nostrils evenly sized",
            "mouth": "lips closed and level, corners symmetric",
            "cheeks": "smooth rounded cheekbones without dents",
            "jawline": "clean tapered jaw, chin centred",
            "skin_lumpiness": "glossy matcap shows smooth even highlights on forehead"}},
        "garment_contact_and_drape": {"verdict": "REJECT",
                                      "floating_or_hovering_gaps": ["collar stands ~1.5 cm off the neck in oblique view"],
                                      "clipping": [], "rigid_lampshade_artifacts": [],
                                      "observations": "skirt falls naturally but neckline hovers off the body"},
        "reference_fidelity": {"verdict": "PASS", "biggest_deviation": "embroidered hem band is narrower than concept"},
        "player_ship_verdict": ROUTE_DOWN,
        "confidence": 0.8,
    }
    v.update(over)
    return v


def selftest() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: Any = "") -> None:
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -> {detail}" if not cond else ""))
        if not cond:
            failures.append(name)

    print("Router cases:")
    ship_v = _sample_verdict(what_shouldnt_be_there=[], player_ship_verdict=ROUTE_SHIP,
                             garment_contact_and_drape={"verdict": "PASS", "floating_or_hovering_gaps": [],
                                                        "clipping": [], "rigid_lampshade_artifacts": [],
                                                        "observations": "neckline and shoulders rest on the skin"})
    up_v = _sample_verdict(player_ship_verdict=ROUTE_UP, confidence=0.85,
                           face_appeal_and_anatomy={"verdict": "REJECT", "observations": {
                               "eyes": "left eye socket collapsed, iris smeared", "nose": "nose bridge melted sideways",
                               "mouth": "upper lip fused into philtrum", "cheeks": "right cheek bulges like a tumour",
                               "jawline": "jaw asymmetric, chin offset left", "skin_lumpiness": "matcap shows blobby lumps"}})
    cases = [
        ("clean + critic SHIP -> SHIP final", [], [], ship_v, (), (), ROUTE_SHIP, True),
        ("clean, no critic -> ESCALATE_BLIND_CRITIC (not final)", [], [], None, (), (), ROUTE_ESCALATE, False),
        ("WorldGrid -> FIX_DOWNSTREAM", ["WORLD_GRID_FALLBACK_MATERIAL (M_Dress)"], [], None, (), (), ROUTE_DOWN, True),
        ("view-prefixed WorldGrid -> FIX_DOWNSTREAM", ["FRONT_X0_UNCOMPILED_OR_WORLDGRID_FALLBACK_G_BUFFER (x)"], [],
         None, (), (), ROUTE_DOWN, True),
        ("collar gap -> FIX_DOWNSTREAM", ["GARMENT_COLLAR_FLOATING_GAP (collar_rim p95 18.3 mm > 12.0 mm)"], [], None,
         (), (), ROUTE_DOWN, True),
        ("mip gutter + mud -> FIX_DOWNSTREAM", ["TIGHT_UV_ISLAND_GUTTER_MIP_BLEED_RISK (2.1 px)",
                                                "BAKED_SHADOW_MUD_IN_BASECOLOR (0.51)"], [], None, (), (), ROUTE_DOWN, True),
        ("collider hover -> FIX_DOWNSTREAM", ["COLLIDER_CAPSULE_INFLATION_HOVER (9 mm)"], [], None, (), (), ROUTE_DOWN, True),
        ("face detection collapse -> UPSTREAM", [], ["FACE_DETECTION_COLLAPSE (det 0.31 < 0.70)"], None, (), (),
         ROUTE_UP, True),
        ("upstream dominates downstream", ["GARMENT_COLLAR_FLOATING_GAP (x)", "WORLD_GRID_FALLBACK_MATERIAL (y)"],
         ["FACE_IDENTITY_DRIFT (cos 0.12)"], None, (), (), ROUTE_UP, True),
        ("hand collapse -> UPSTREAM", [], ["HAND_ANATOMY_COLLAPSE (3 fingers)"], None, (), (), ROUTE_UP, True),
        ("laplacian + camouflage -> UPSTREAM", ["FACE_LAPLACIAN_LUMPINESS (p90 0.031)"],
         ["FACE_NORMAL_RELIEF_CAMOUFLAGE (p90 41 deg)"], None, (), (), ROUTE_UP, True),
        ("multi-signal Tier-1 face collapse (lumpiness + 3D asym) -> UPSTREAM",
         ["FACE_SKIN_LUMPINESS (p90 3.2 mm)", "FACE_3D_MIRROR_ASYMMETRY (p95 7.5 mm)"], [], None, (), (),
         ROUTE_UP, True),
        ("camouflage alone -> ESCALATE_BLIND_CRITIC", [], [], None, (), ["FACE_NORMAL_RELIEF_CAMOUFLAGE (WARN)"],
         ROUTE_ESCALATE, False),
        ("identity drift WARN only -> ESCALATE_BLIND_CRITIC", [], [], None, (), ["FACE_IDENTITY_DRIFT (cos 0.41)"],
         ROUTE_ESCALATE, False),
        ("critic REJECT_UPSTREAM_REROLL -> UPSTREAM", [], [], up_v, (), (), ROUTE_UP, True),
        ("critic FIX_DOWNSTREAM -> FIX_DOWNSTREAM", [], [], _sample_verdict(), (), (), ROUTE_DOWN, True),
        ("tier1 FAIL beats critic SHIP", ["SOLE_OFF_GROUND_Z (-489.6 mm)"], [], ship_v, (), (), ROUTE_DOWN, True),
        ("critic reroll at low confidence -> ESCALATE_BLIND_CRITIC (not final)", [], [], dict(
            up_v, confidence=0.2, face_appeal_and_anatomy=ship_v["face_appeal_and_anatomy"]), (), (), ROUTE_ESCALATE, False),
        ("critic SHIP at low confidence -> ESCALATE_BLIND_CRITIC (not final)", [], [], dict(
            ship_v, confidence=0.2), (), (), ROUTE_ESCALATE, False),
        ("critic SHIP at low confidence does NOT clear Tier-1 WARN suspect -> ESCALATE_BLIND_CRITIC", [], [], dict(
            ship_v, confidence=0.2), ["WEBBED_UPPER_THIGHS"], (), ROUTE_ESCALATE, False),
        ("critic FIX_DOWNSTREAM at low confidence -> ESCALATE_BLIND_CRITIC (not final)", [], [], dict(
            _sample_verdict(), confidence=0.2), (), (), ROUTE_ESCALATE, False),
        ("critic face REJECT + tier2 WARN -> UPSTREAM", [], [], dict(_sample_verdict(), face_appeal_and_anatomy=
         up_v["face_appeal_and_anatomy"]), (), ["FACE_LANDMARK_ASYMMETRY (roll 9 deg)"], ROUTE_UP, True),
        ("body pose collapse -> UPSTREAM", [], ["BODY_POSE_ANATOMY_COLLAPSE (limb asym 0.45)"], None, (), (), ROUTE_UP, True),
        ("multiview normal collapse + laplacian -> UPSTREAM", ["FACE_LAPLACIAN_LUMPINESS (p90 0.031)"],
         ["FACE_MULTIVIEW_NORMAL_COLLAPSE (l35 33 deg)"], None, (), (), ROUTE_UP, True),
        ("skirt lampshade balloon -> FIX_DOWNSTREAM", ["GARMENT_SKIRT_LAMPSHADE_BALLOON (p90 120 mm)"], [], None, (), (),
         ROUTE_DOWN, True),
        ("C5: WEBBED_UPPER_THIGHS FAIL beats critic SHIP -> UPSTREAM", ["WEBBED_UPPER_THIGHS"], [], ship_v, (), (),
         ROUTE_UP, True),
        ("C5: FACE_NORMAL_RELIEF_CAMOUFLAGE FAIL beats critic SHIP -> UPSTREAM", [], ["FACE_NORMAL_RELIEF_CAMOUFLAGE"],
         ship_v, (), (), ROUTE_UP, True),
        ("C5: FACE_SKIN_LUMPINESS FAIL beats critic SHIP -> UPSTREAM", ["FACE_SKIN_LUMPINESS"], [], ship_v, (), (),
         ROUTE_UP, True),
        ("C5: BODY_STRUCTURE_MISMATCH FAIL beats critic SHIP -> UPSTREAM", [], ["BODY_STRUCTURE_MISMATCH"], ship_v,
         (), (), ROUTE_UP, True),
        ("C5: WEBBED_UPPER_THIGHS WARN cleared by critic SHIP -> SHIP", [], [], ship_v, ["WEBBED_UPPER_THIGHS"], (),
         ROUTE_SHIP, True),
    ]
    for name, t1, t2, v, w1, w2, want, want_final in cases:
        d = route_failures(t1, t2, v, w1, w2)
        final_ok = d["final"] == want_final
        check(name, d["route"] == want and final_ok, d)
    d_low_ship = route_failures([], [], dict(ship_v, confidence=0.2), ["WEBBED_UPPER_THIGHS"], ())
    check("low-conf SHIP keeps unresolved suspect & cites critic_min_confidence",
          d_low_ship["route"] == ROUTE_ESCALATE and d_low_ship["final"] is False
          and d_low_ship["needs_blind_critic"] is True
          and any("critic_min_confidence" in r for r in d_low_ship["reasons"])
          and any("unresolved" in r for r in d_low_ship["reasons"]),
          d_low_ship)
    # C5: BODY_STRUCTURE_MISMATCH must NOT falsely log face_laplacian/asymmetry + FACE_NORMAL_RELIEF_CAMOUFLAGE
    d_bsm = route_failures([], ["BODY_STRUCTURE_MISMATCH"], None, (), ["FACE_NORMAL_RELIEF_CAMOUFLAGE"])
    check("C5: BODY_STRUCTURE_MISMATCH split out of _FACE_GEOM",
          d_bsm["route"] == ROUTE_UP and not any("face_laplacian/asymmetry" in r for r in d_bsm["upstream_hard"]),
          d_bsm["upstream_hard"])
    check("leading token parse", leading_token("GARMENT_COLLAR_FLOATING_GAP (collar_rim p95 18.3 mm)")
          == "GARMENT_COLLAR_FLOATING_GAP")
    check("SLOT token with spaces preserves suffix",
          leading_token("SLOT_Default Material_NORMAL_MAP_NOT_NON_COLOR (sRGB)")
          == "SLOT_DEFAULT_MATERIAL_NORMAL_MAP_NOT_NON_COLOR"
          and sanitize_flag_token("SLOT_Default Material_NORMAL_MAP_NOT_NON_COLOR (sRGB)")
          == "SLOT_*_NORMAL_MAP_NOT_NON_COLOR")
    check("dict flag parse", leading_token({"flag": "face_detection_collapse", "severity": "FAIL"})
          == "FACE_DETECTION_COLLAPSE")
    f, w = collect_report_flags({"status": "FAIL", "flags": ["A_B (1)"], "warnings": ["C_D"],
                                 "ue": {"FailureCode": "GARMENT_FLOATING_AND_POKE_THROUGH",
                                        "failure_codes": ["MODULAR_SEAM_CRACK", "NONE", "PASS"]},
                                 "face": {"flags": [{"code": "FACE_IDENTITY_DRIFT", "severity": "WARN"}]}})
    check("recursive report + UE FailureCode & failure_codes collection",
          f == ["A_B", "GARMENT_FLOATING_AND_POKE_THROUGH", "MODULAR_SEAM_CRACK"]
          and sorted(w) == ["C_D", "FACE_IDENTITY_DRIFT"], (f, w))
    f_wonly, w_wonly = collect_report_flags({
        "status": "WARN",
        "flags": [],
        "warnings": ["GARMENT_COLLAR_FLOATING_GAP (minor)"],
        "garment_fit": {"passed": False, "failure_code": "GARMENT_COLLAR_FLOATING_GAP"},
        "skin_check": {"passed": True, "failure_code": "SHOULD_BE_IGNORED", "failure_codes": ["ALSO_IGNORED"]},
    })
    check("collect_report_flags preserves warning-only failure_code & skips passed=True",
          f_wonly == [] and w_wonly == ["GARMENT_COLLAR_FLOATING_GAP"], (f_wonly, w_wonly))

    with tempfile.TemporaryDirectory() as td_iter:
        st_path = Path(td_iter) / "qa_escalation_state.json"
        d1 = apply_fix_iteration_gate(route_failures(["GARMENT_COLLAR_FLOATING_GAP"], [], None), st_path, 2)
        d2 = apply_fix_iteration_gate(route_failures(["GARMENT_COLLAR_FLOATING_GAP"], [], None), st_path, 2)
        d3 = apply_fix_iteration_gate(route_failures(["GARMENT_COLLAR_FLOATING_GAP"], [], None), st_path, 2)
        check("max-2-iteration gate (1=DOWN, 2=DOWN, 3=UPSTREAM, needs_blind_critic=False)",
              d1["route"] == ROUTE_DOWN and d2["route"] == ROUTE_DOWN and d3["route"] == ROUTE_UP
              and d3.get("iteration_cap_tripped") and d3.get("needs_blind_critic") is False,
              (d1["route"], d2["route"], d3["route"], d3.get("needs_blind_critic")))

    print("Schema / semantic validation:")
    for name, v, want_valid in [
        ("valid FIX_DOWNSTREAM sample", _sample_verdict(), True),
        ("valid SHIP sample", ship_v, True),
        ("valid REJECT_UPSTREAM_REROLL sample", up_v, True),
        ("vague 'looks fine' rejected", dict(_sample_verdict(), reference_fidelity={"verdict": "PASS",
                                                                                  "biggest_deviation": "Looks fine."}),
         False),
        ("SHIP with REJECT section rejected", _sample_verdict(player_ship_verdict=ROUTE_SHIP), False),
        ("confidence 1.5 rejected", _sample_verdict(confidence=1.5), False),
        ("confidence NaN rejected", _sample_verdict(confidence=float("nan")), False),
        ("confidence Inf rejected", _sample_verdict(confidence=float("inf")), False),
        ("missing key rejected", {k: v for k, v in _sample_verdict().items() if k != "reference_fidelity"}, False),
        ("extra key rejected", dict(_sample_verdict(), praise="beautiful"), False),
        ("bad enum rejected", _sample_verdict(player_ship_verdict="MAYBE"), False),
        ("garment REJECT w/o items rejected", dict(_sample_verdict(), garment_contact_and_drape={
            "verdict": "REJECT", "floating_or_hovering_gaps": [], "clipping": [], "rigid_lampshade_artifacts": [],
            "observations": "something about the dress feels off"}), False),
    ]:
        errs, _ = validate_verdict(v, ["ref_concept.png", "panel_A.png"])
        check(name, (not errs) == want_valid, errs)
    check("fenced reply extraction", extract_json_object("Sure!\n```json\n{\"a\": 1}\n```") == {"a": 1})
    check("multi-fence reply extraction",
          extract_json_object("Notes:\n```text\nhello\n```\nVerdict:\n```json\n{\"a\": 2}\n```") == {"a": 2})
    check("raw_decode prose fallback", extract_json_object("Here {not json} -> {\"a\": 3} thanks!") == {"a": 3})
    multi_reply = (
        "Checking schema skeleton:\n```json\n"
        + json.dumps({"player_ship_verdict": "SHIP|FIX_DOWNSTREAM|REJECT_UPSTREAM_REROLL", "confidence": 0.0})
        + "\n```\nFirst draft:\n```json\n"
        + json.dumps(_sample_verdict())
        + "\n```\nFinal verdict:\n"
        + json.dumps(ship_v)
    )
    check("multi-JSON extraction prefers LAST schema-valid verdict over skeleton & draft",
          extract_json_object(multi_reply) == ship_v)
    fenced_note_then_bare = "Scratch:\n```json\n{\"note\": \"checking\"}\n```\n" + json.dumps(ship_v)
    check("non-verdict fenced block does not shadow bare verdict",
          extract_json_object(fenced_note_then_bare) == ship_v)
    check("schema itself validates sample via file round-trip",
          not schema_validate(json.loads(json.dumps(_sample_verdict(), allow_nan=False)),
                              json.loads(json.dumps(VERDICT_SCHEMA, allow_nan=False))))

    print("Sanitizers:")
    dg = build_optics_digest([{"status": "FAIL", "input_path": "C:/x/medieval_v3.glb", "triangle_count": 12,
                               "asset_name": "SK_Hero", "aov_contact_sheet_path": "C:/a.png",
                               "face": {"det_score": 0.31, "file": "x"},
                               "flags": ["SLOT_M_Dress_v2_NORMAL_MAP_NOT_NON_COLOR (sRGB)", "SOLE_OFF_GROUND_Z (1 mm)"],
                               "warnings": ["REF_FRONT_X0_COLOR_CHROMA_DRIFT (22)"]}])
    blob = json.dumps(dg)
    check("digest drops paths/names", "C:/" not in blob and "SK_Hero" not in blob and "M_Dress" not in blob, blob)
    check("digest keeps flags + floats", "SLOT_*_NORMAL_MAP_NOT_NON_COLOR" in dg["fail_flags"]
          and dg["metrics"].get("face.det_score") == 0.31 and dg["metrics"].get("triangle_count") == 12.0, dg)
    check("brief leak detection", bool(brief_leaks("Noblewoman v3 after tripo fix, see C:/out/a.png"))
          and not brief_leaks("Lovely medieval noblewoman in a fitted crimson wool tunic dress"))

    print("Packet build + leak scan (synthetic):")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src = td_p / "secret_slug_v7" / "qa_raw_tripo"
        src.mkdir(parents=True)
        ref_img = Image.new("RGB", (400, 600), (200, 190, 180))
        ref_img.save(src / "01_front.png")
        strip = np.full((900, 3000, 4), (51, 51, 51, 255), np.uint8)
        strip[:60] = (18, 18, 18, 255)
        strip[20:40, 10:300] = (255, 60, 60, 255)  # fake 'GATE 1 MESH QA: FAIL' text
        strip[60:90] = (28, 28, 28, 255)
        from PIL import PngImagePlugin
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Comment", "secret_slug_v7 attempt 12")
        Image.fromarray(strip, "RGBA").save(src / "qa_mesh_aov_strip.png", pnginfo=meta)
        ns = argparse.Namespace(brief="Lovely medieval noblewoman in a fitted crimson wool tunic dress",
                                ref_image=str(src / "01_front.png"), strip=[str(src / "qa_mesh_aov_strip.png")],
                                panel_desc=None, optics_summary=None, include_optics_digest=False,
                                out_dir=str(td_p / "neutral"), backend="packet", dry_run=True, strict=True,
                                keep_headers=False, fal_model=DEFAULT_FAL_MODEL, fal_endpoint=DEFAULT_FAL_ENDPOINT,
                                yes_paid=False, timeout=180.0)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            rc = build_packet(ns)
        pk = td_p / "neutral" / PACKET_DIRNAME
        check("packet builds (strict)", rc == 0, rc)
        names = sorted(f.name for f in pk.iterdir()) if pk.exists() else []
        check("packet layout", names == ["brief.txt", "packet_manifest.json", "panel_A.png", "prompt.md",
                                         "ref_concept.png", "verdict_schema.json"], names)
        if pk.exists():
            with Image.open(pk / "panel_A.png") as im:
                check("panel downscaled to <= 2048 and header cropped", max(im.size) == 2048 and im.size[1] < 900 * 2048
                      / 3000, im.size)
                check("panel metadata stripped", not im.info.get("Comment") and not _png_has_text_chunks(pk / "panel_A.png"))
            check("leak scan clean", not scan_packet_for_leaks(pk, forbidden_terms_for([src / "01_front.png",
                                                                                         src / "qa_mesh_aov_strip.png"])))
            (pk / "prompt.md").write_text("see secret_slug_v7/qa_mesh_aov_strip.png", encoding="utf-8")
            check("leak scan catches planted leak", bool(scan_packet_for_leaks(pk, forbidden_terms_for(
                [src / "qa_mesh_aov_strip.png"]))))
        ns5 = argparse.Namespace(**dict(vars(ns), strip=[str(src / "qa_mesh_aov_strip.png")] * 5))
        with contextlib.redirect_stderr(io.StringIO()):
            check("> 4 panels refused", build_packet(ns5) == 2)
        ns0 = argparse.Namespace(**dict(vars(ns), strip=[]))
        with contextlib.redirect_stderr(io.StringIO()):
            check("0 panels refused", build_packet(ns0) == 2)
        # H13: generic stems (front.png / face.png) must NOT false-positive against static prompt/schema
        gen_dir = td_p / "generic_test"
        gen_dir.mkdir()
        ref_img.save(gen_dir / "front.png")
        ref_img.save(gen_dir / "face.png")
        ns_gen = argparse.Namespace(**dict(vars(ns), ref_image=str(gen_dir / "front.png"),
                                           strip=[str(gen_dir / "face.png")], out_dir=str(td_p / "neutral_gen")))
        with contextlib.redirect_stdout(io.StringIO()):
            rc_gen = build_packet(ns_gen)
        check("H13 generic stems front.png/face.png pass strict leak scan", rc_gen == 0)

        # Bottom footer + taller (14%) top banner stripping
        bf_arr = np.full((500, 1000, 3), (120, 130, 140), np.uint8)
        bf_arr[:70] = (20, 20, 20)
        bf_arr[25:45, 20:260] = (240, 240, 240)   # 14% top header
        bf_arr[440:] = (24, 24, 28)
        bf_arr[455:480, 30:350] = (255, 70, 70)   # 12% bottom verdict footer
        bf_src = td_p / "ado_footer_strip.png"
        bf_dst = td_p / "ado_footer_strip_clean.png"
        Image.fromarray(bf_arr, "RGB").save(bf_src)
        bf_info = sanitize_image(bf_src, bf_dst, crop_header=True)
        check("taller (14%) top header + bottom status footer cropped",
              bf_info["header_cropped_px"] == 70 and bf_info["footer_cropped_px"] == 60
              and bf_info["size"] == [1000, 370], bf_info)

        # Bright-background (255) Panel 3 verdict badge masking (_txt 0.35 darkening -> lum ~89)
        lf_arr = np.full((512, 1536, 3), (255, 255, 255), np.uint8)
        lf_arr[:, 511:513] = (90, 90, 90)
        lf_arr[:, 1023:1025] = (90, 90, 90)
        # Simulate darkened _txt backdrop (255*0.35=89) + red FAIL text on Panel 3 bottom
        lf_arr[455:505, 1024 + 7:1024 + 260] = (89, 89, 89)
        lf_arr[470:485, 1024 + 12:1024 + 100] = (255, 60, 60)
        # Simulate top header text box on Panel 1
        lf_arr[6:30, 7:220] = (89, 89, 89)
        lf_arr[12:22, 12:60] = (235, 235, 235)
        lf_src = td_p / "bright_learned_face_strip.png"
        lf_dst = td_p / "bright_learned_face_out.png"
        Image.fromarray(lf_arr, "RGB").save(lf_src)
        lf_info = sanitize_image(lf_src, lf_dst, crop_header=True)
        with Image.open(lf_dst) as im_lf:
            out_lf = np.asarray(im_lf)
        check("bright-bg Panel 3 verdict badge masked (box_lum <= 95)",
              lf_info["verdict_badge_masked"] and tuple(out_lf[475, 1024 + 40]) == (32, 32, 32)
              and tuple(out_lf[16, 30]) == (32, 32, 32), lf_info)

        # Sibling qa_learned_face_strip_clean.png automatic preference
        sib_dir = td_p / "sib_strip"
        sib_dir.mkdir()
        Image.fromarray(lf_arr, "RGB").save(sib_dir / "qa_learned_face_strip.png")
        clean_arr = np.full((512, 1536, 3), (200, 180, 160), np.uint8)
        Image.fromarray(clean_arr, "RGB").save(sib_dir / "qa_learned_face_strip_clean.png")
        sib_dst = td_p / "sib_out.png"
        sib_info = sanitize_image(sib_dir / "qa_learned_face_strip.png", sib_dst, crop_header=True)
        with Image.open(sib_dst) as im_sib:
            out_sib = np.asarray(im_sib)
        check("sibling qa_learned_face_strip_clean.png preferred automatically",
              sib_info["used_clean_sibling"] is True and tuple(out_sib[256, 256]) == (200, 180, 160), sib_info)

        # _parse_dotenv_fallback quoted value with inline # comment
        env_f = td_p / ".env.test"
        env_f.write_text('BC_TEST_Q="val # inside" # trailing comment\nBC_TEST_SQ=\'single_val\' # cmt\n', encoding="utf-8")
        os.environ.pop("BC_TEST_Q", None)
        os.environ.pop("BC_TEST_SQ", None)
        _parse_dotenv_fallback(env_f)
        check("dotenv fallback strips inline # comment after quoted value",
              os.environ.pop("BC_TEST_Q", None) == "val # inside"
              and os.environ.pop("BC_TEST_SQ", None) == "single_val")

    print(f"\nSELFTEST {'PASSED' if not failures else 'FAILED'}: {len(failures)} failure(s)")
    return 0 if not failures else 1


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build a context-isolated Tier-3 blind critic packet.",
                                epilog="Sub-commands: `ingest`, `route` (see module docstring).")
    p.add_argument("--selftest", action="store_true", help="Run router/schema/sanitizer self tests and exit.")
    p.add_argument("--brief", help="Plain-language art brief (no filenames, versions or fix history).")
    p.add_argument("--ref-image", help="Locked Stage-1 2D concept image.")
    p.add_argument("--strip", action="append", help=f"Focused diagnostic strip PNG (repeatable, max {MAX_PANELS}).")
    p.add_argument("--panel-desc", action="append",
                   help="Optional neutral description per --strip (same order); default inferred from file type.")
    p.add_argument("--optics-summary", action="append", help="Tier-1/Tier-2 report JSON (repeatable).")
    p.add_argument("--include-optics-digest", action="store_true",
                   help="Include a neutral numeric digest of --optics-summary (default OFF: judge pixels first).")
    p.add_argument("--out-dir", help="Output dir (default: neutral temp dir). Packet goes in <out-dir>/blind_critic_packet.")
    p.add_argument("--backend", choices=["packet", "fal"], default="packet")
    p.add_argument("--dry-run", action="store_true", help="fal backend: print the request without sending.")
    p.add_argument("--yes-paid", action="store_true", help="fal backend: actually send the paid request.")
    p.add_argument("--fal-endpoint", default=DEFAULT_FAL_ENDPOINT)
    p.add_argument("--fal-model", default=DEFAULT_FAL_MODEL)
    p.add_argument("--timeout", type=float, default=180.0,
                   help="fal backend: client timeout in seconds for fal_client.subscribe (default: 180.0).")
    p.add_argument("--keep-headers", action="store_true", help="Do not crop burned-in top status headers.")
    p.add_argument("--strict", action="store_true",
                   help="Fail on brief leaks, leaking packet path, or detail-starved (> 2x downscaled) panels.")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "ingest":
        ip = argparse.ArgumentParser(prog="blind_critic.py ingest")
        ip.add_argument("--packet", required=True)
        ip.add_argument("--verdict", required=True, help="Critic reply file (JSON, fences tolerated) or '-' for stdin.")
        ip.add_argument("--out", help="Default: <packet>/../blind_critic_verdict.json")
        a = ip.parse_args(argv[1:])
        return ingest_verdict(Path(a.packet), a.verdict, Path(a.out) if a.out else None)
    if argv and argv[0] == "route":
        rp = argparse.ArgumentParser(prog="blind_critic.py route")
        rp.add_argument("--mesh-report", action="append", help="Tier-1 mesh_qa_report.json (repeatable).")
        rp.add_argument("--ue-report", action="append", help="Tier-1 ue_gpu_qa_report.json (repeatable).")
        rp.add_argument("--learned-report", action="append", help="Tier-2 learned_optics_report.json (repeatable).")
        rp.add_argument("--verdict", help="blind_critic_verdict.json")
        rp.add_argument("--critic-min-confidence", type=float, default=0.4)
        rp.add_argument("--state-file", help="Optional JSON state file enforcing the max-fix-iterations cap across runs.")
        rp.add_argument("--max-fix-iterations", type=int, default=2, help="Max consecutive FIX_DOWNSTREAM iterations before escalating upstream (default: 2).")
        rp.add_argument("--out", help="Also write the routing decision JSON here.")
        return route_cli(rp.parse_args(argv[1:]))
    if argv and argv[0] == "build":
        argv = argv[1:]
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.brief or not args.ref_image:
        print("ERROR: --brief and --ref-image are required (or use --selftest / ingest / route).", file=sys.stderr)
        return 2
    return build_packet(args)


if __name__ == "__main__":
    sys.exit(main())
