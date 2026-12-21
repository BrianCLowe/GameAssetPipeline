"""
GameAssetPipeline — fal.ai Paid 3D Model Comparison & Generation Runner

Runs verified fal.ai Image-to-3D endpoints using `fal-client` with queue submission,
request ID persistence (never re-submitting ambiguous jobs), local GLB + thumbnail download,
and dry-run / cost estimation support.

Verified endpoints (schemas read from https://fal.ai/models/<endpoint>/llms.txt):
  - tripo   : tripo3d/h3.1/image-to-3d            ($0.60 HD tex + detailed geom, or $0.40 std geom)
  - hunyuan : fal-ai/hunyuan-3d/v3.1/pro/image-to-3d ($0.525 with PBR, default 500k faces)
  - rodin   : fal-ai/hyper3d/rodin/v2.5           ($0.40 Gen-2.5-High PBR + delight + hd_texture)
  - meshy   : fal-ai/meshy/v7.1/image-to-3d       ($1.20 4K geometry + PBR textures)

Usage:
  # Dry run (zero cost, validates inputs + shows estimated cost):
  python ArtSource/Scripts/run_fal_3d.py --image ArtSource/References/GildedSet/ref_knight_gilded.jpg --slug gilded_knight --models tripo,hunyuan,rodin,meshy --dry-run

  # Live comparison run (requires credits on fal.ai account):
  python ArtSource/Scripts/run_fal_3d.py --image ArtSource/References/GildedSet/ref_knight_gilded.jpg --slug gilded_knight --models tripo,hunyuan,rodin,meshy
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
ENV_CANDIDATES = [
    Path.cwd() / ".env.local",
    Path.cwd() / ".env",
    PIPELINE_ROOT / ".env.local",
    PIPELINE_ROOT / ".env",
]
DEFAULT_OUT_ROOT = Path.cwd() / "output" / "fal_3d"
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def load_fal_env(env_candidates: list[Path] | None = None) -> bool:
    """Load non-empty env values from candidate .env files without allowing empty keys to shadow real values.
    Returns True when either non-empty FAL_KEY or both FAL_KEY_ID and FAL_KEY_SECRET are configured."""
    candidates = ENV_CANDIDATES if env_candidates is None else env_candidates
    for env_file in candidates:
        if env_file.is_file():
            for k, v in dotenv_values(env_file).items():
                if not k or v is None:
                    continue
                val = v.strip()
                if not val:
                    continue
                if not os.environ.get(k, "").strip():
                    os.environ[k] = val

    for key_name in ("FAL_KEY", "FAL_KEY_ID", "FAL_KEY_SECRET"):
        if key_name in os.environ and not os.environ[key_name].strip():
            os.environ.pop(key_name, None)

    has_fal_key = bool(os.environ.get("FAL_KEY", "").strip())
    has_key_pair = bool(os.environ.get("FAL_KEY_ID", "").strip()) and bool(os.environ.get("FAL_KEY_SECRET", "").strip())
    return has_fal_key or has_key_pair


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    endpoint_id: str
    estimated_usd: float
    pricing_note: str


MODELS: dict[str, ModelSpec] = {
    "tripo": ModelSpec(
        key="tripo",
        label="Tripo H3.1",
        endpoint_id="tripo3d/h3.1/image-to-3d",
        estimated_usd=0.60,
        pricing_note="$0.40 HD textures + $0.20 detailed geometry",
    ),
    "tripo_mv": ModelSpec(
        key="tripo_mv",
        label="Tripo H3.1 Multiview",
        endpoint_id="tripo3d/h3.1/multiview-to-3d",
        estimated_usd=0.60,
        pricing_note="$0.40 HD textures + $0.20 detailed geometry (2-4 views [front,left,back,right])",
    ),
    "hunyuan": ModelSpec(
        key="hunyuan",
        label="Hunyuan 3D v3.1 Pro",
        endpoint_id="fal-ai/hunyuan-3d/v3.1/pro/image-to-3d",
        estimated_usd=0.525,
        pricing_note="$0.375 base + $0.15 PBR (default 500k faces)",
    ),
    "hunyuan36": ModelSpec(
        key="hunyuan36",
        label="Hunyuan 3D v3.6",
        endpoint_id="hunyuan-3d/v3.6/image-to-3d",
        estimated_usd=1.40,
        pricing_note="$1.40 textured 4K PBR (up to 2M faces, delighted albedo)",
    ),
    "hunyuan36_mv": ModelSpec(
        key="hunyuan36_mv",
        label="Hunyuan 3D v3.6 Multiview",
        endpoint_id="hunyuan-3d/v3.6/image-to-3d",
        estimated_usd=2.00,
        pricing_note="$2.00 multiview 4K PBR (front + left/back/right views, up to 2M faces)",
    ),
    "rodin": ModelSpec(
        key="rodin",
        label="Hyper3D Rodin v2.5",
        endpoint_id="fal-ai/hyper3d/rodin/v2.5",
        estimated_usd=0.40,
        pricing_note="$0.40 Gen-2.5-High PBR (no HighPack addon)",
    ),
    "meshy": ModelSpec(
        key="meshy",
        label="Meshy 7.1",
        endpoint_id="fal-ai/meshy/v7.1/image-to-3d",
        estimated_usd=1.20,
        pricing_note="$0.80 base + $0.40 textures & PBR (4K geometry)",
    ),
}


def build_arguments(
    model_key: str,
    image_url: str,
    symmetry: str = "auto",
    image_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Build verified payload matching each endpoint's official llms.txt schema."""
    if model_key == "tripo":
        return {
            "image_url": image_url,
            "texture": True,
            "pbr": True,
            "texture_quality": "detailed",
            "geometry_quality": "detailed",
            "texture_alignment": "original_image",
            "orientation": "default",
            "quad": False,
        }
    if model_key == "tripo_mv":
        urls = image_urls or [image_url]
        if not (2 <= len(urls) <= 4):
            raise ValueError(f"tripo_mv requires 2 to 4 image URLs [front, left, back, right], got {len(urls)}")
        return {
            "image_urls": urls,
            "texture": True,
            "pbr": True,
            "texture_quality": "detailed",
            "geometry_quality": "detailed",
            "texture_alignment": "original_image",
            "orientation": "default",
            "quad": False,
        }
    if model_key == "hunyuan":
        return {
            "input_image_url": image_url,
            "generate_type": "Normal",
            "enable_pbr": True,
        }
    if model_key == "hunyuan36":
        return {
            "image_url": image_url,
            "generate_type": "Normal",
            "face_count": 2000000,
            "enable_pbr": True,
            "texture_resolution": "4k",
            "texture_format": "png",
            "bake_lighting": False,
        }
    if model_key == "hunyuan36_mv":
        urls = image_urls or [image_url]
        if not (2 <= len(urls) <= 4):
            raise ValueError(f"hunyuan36_mv requires 2 to 4 image URLs [front, left, back, right], got {len(urls)}")
        view_names = ["left", "back", "right"]
        extra_views = [
            {"view": view_names[idx - 1], "image_url": u}
            for idx, u in enumerate(urls[1:], start=1)
        ]
        return {
            "image_url": urls[0],
            "view_images": extra_views,
            "generate_type": "Normal",
            "face_count": 2000000,
            "enable_pbr": True,
            "texture_resolution": "4k",
            "texture_format": "png",
            "bake_lighting": False,
        }
    if model_key == "rodin":
        return {
            "image_urls": [image_url],
            "tier": "Gen-2.5-High",
            "geometry_file_format": "glb",
            "material": "PBR",
            "quality_mesh_option": "Auto",
            "texture_mode": "high",
            "hd_texture": True,
            "texture_delight": True,
            "preview_render": True,
        }
    if model_key == "meshy":
        return {
            "image_url": image_url,
            "model_type": "standard",
            "topology": "triangle",
            "target_polycount": 100000,
            "symmetry_mode": symmetry,
            "should_remesh": True,
            "should_texture": True,
            "enable_pbr": True,
            "geometry_resolution": "4k",
        }
    raise ValueError(f"Unknown model key: {model_key}")


def extract_glb_and_preview(model_key: str, result: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract primary GLB URL and optional preview image URL from verified output schemas."""
    glb_url: str | None = None
    preview_url: str | None = None

    if model_key in ("tripo", "tripo_mv"):
        mesh = result.get("model_mesh") or {}
        glb_url = mesh.get("url")
        if not glb_url:
            urls = result.get("model_urls") or {}
            glb_obj = urls.get("pbr_model") or urls.get("glb") or urls.get("model")
            if isinstance(glb_obj, dict):
                glb_url = glb_obj.get("url")
            elif isinstance(glb_obj, str):
                glb_url = glb_obj
        rendered = result.get("rendered_image") or {}
        preview_url = rendered.get("url")

    elif model_key in ("hunyuan", "hunyuan36", "hunyuan36_mv"):
        glb_obj = result.get("model_glb") or {}
        glb_url = glb_obj.get("url") if isinstance(glb_obj, dict) else (glb_obj if isinstance(glb_obj, str) else None)
        if not glb_url:
            urls = result.get("model_urls") or {}
            fallback_obj = urls.get("glb") or urls.get("pbr_model") or urls.get("model")
            if isinstance(fallback_obj, dict):
                glb_url = fallback_obj.get("url")
            elif isinstance(fallback_obj, str):
                glb_url = fallback_obj
        thumb = result.get("thumbnail") or {}
        preview_url = thumb.get("url") if isinstance(thumb, dict) else (thumb if isinstance(thumb, str) else None)

    elif model_key == "rodin":
        mesh = result.get("model_mesh") or {}
        glb_url = mesh.get("url")
        for extra in result.get("model_meshes") or []:
            if isinstance(extra, dict) and str(extra.get("file_name", "")).lower().endswith(".glb"):
                if not glb_url or "pbr" in str(extra.get("file_name", "")).lower():
                    glb_url = extra.get("url") or glb_url
        textures = result.get("textures") or []
        if textures and isinstance(textures[0], dict):
            preview_url = textures[0].get("url")

    elif model_key == "meshy":
        glb_obj = result.get("model_glb") or {}
        glb_url = glb_obj.get("url") if isinstance(glb_obj, dict) else (glb_obj if isinstance(glb_obj, str) else None)
        if not glb_url:
            urls = result.get("model_urls") or {}
            fallback_obj = urls.get("glb") or urls.get("pbr_model") or urls.get("model")
            if isinstance(fallback_obj, dict):
                glb_url = fallback_obj.get("url")
            elif isinstance(fallback_obj, str):
                glb_url = fallback_obj
        thumb = result.get("thumbnail") or {}
        preview_url = thumb.get("url") if isinstance(thumb, dict) else (thumb if isinstance(thumb, str) else None)

    return glb_url, preview_url


def is_allowed_download_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme == "https" and bool(parsed.netloc)


def download_file(url: str, dest: Path) -> int:
    if not is_allowed_download_url(url):
        raise ValueError(f"Refusing non-HTTPS download URL: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        with httpx.stream("GET", url, timeout=180.0, follow_redirects=True) as resp:
            for hop in resp.history:
                if not is_allowed_download_url(str(hop.url)):
                    raise ValueError(f"Refusing non-HTTPS redirect hop URL: {hop.url}")
            if not is_allowed_download_url(str(resp.url)):
                raise ValueError(f"Refusing non-HTTPS redirect target URL: {resp.url}")
            resp.raise_for_status()
            total = 0
            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    fh.write(chunk)
                    total += len(chunk)
        os.replace(part_path, dest)
        return total
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _preview_extension_from_url(url: str) -> str:
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if ext == ".jpeg":
        return ".jpg"
    if ext in (".png", ".jpg", ".webp"):
        return ext
    return ".png"


def run_single_model(
    spec: ModelSpec,
    image_url: str,
    out_dir: Path,
    symmetry: str,
    image_urls: list[str] | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    import fal_client

    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s}")

    model_dir = out_dir / spec.key
    model_dir.mkdir(parents=True, exist_ok=True)
    args = build_arguments(spec.key, image_url, symmetry=symmetry, image_urls=image_urls)
    t0 = time.monotonic()

    # Dedicated SyncClient per worker avoids unsynchronized lazy initialization of fal_client.sync_client._client
    client = fal_client.SyncClient()
    try:
        print(f"[{spec.key}] Submitting to {spec.endpoint_id} ...")
        try:
            # Submit once via queue API and immediately record request_id so we never double-submit.
            handler = client.submit(spec.endpoint_id, arguments=args)
        except Exception as exc:
            err_text = str(exc)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 403 or "403" in err_text or "Exhausted balance" in err_text or "User is locked" in err_text:
                print(
                    f"[{spec.key}] HTTP 403 (not retrying): {err_text}\n"
                    f"  -> Check billing/credits at https://fal.ai/dashboard/usage-billing/credits",
                    file=sys.stderr,
                )
            else:
                print(f"[{spec.key}] Submit failed: {err_text}", file=sys.stderr)
            return {
                "model": spec.key,
                "endpoint_id": spec.endpoint_id,
                "status": "submit_error",
                "error": err_text,
            }

        request_id = handler.request_id
        submit_meta = {
            "model": spec.key,
            "endpoint_id": spec.endpoint_id,
            "request_id": request_id,
            "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arguments": args,
        }
        (model_dir / "request.json").write_text(json.dumps(submit_meta, indent=2), encoding="utf-8")
        print(f"[{spec.key}] Queued request_id={request_id}")

        try:
            completed = False
            for event in handler.iter_events(with_logs=False, interval=2.0):
                if isinstance(event, fal_client.Completed):
                    completed = True
                    break
                if (time.monotonic() - t0) >= timeout_s:
                    elapsed_to = round(time.monotonic() - t0, 1)
                    print(
                        f"[{spec.key}] Timed out after {elapsed_to}s (limit {timeout_s:.0f}s, request_id={request_id})",
                        file=sys.stderr,
                    )
                    return {
                        "model": spec.key,
                        "label": spec.label,
                        "endpoint_id": spec.endpoint_id,
                        "request_id": request_id,
                        "status": "timeout",
                        "elapsed_s": elapsed_to,
                        "error": f"Timed out after {elapsed_to}s (limit {timeout_s:.0f}s)",
                    }
            if not completed:
                elapsed_to = round(time.monotonic() - t0, 1)
                if elapsed_to >= timeout_s:
                    print(
                        f"[{spec.key}] Timed out after {elapsed_to}s (limit {timeout_s:.0f}s, request_id={request_id})",
                        file=sys.stderr,
                    )
                    return {
                        "model": spec.key,
                        "label": spec.label,
                        "endpoint_id": spec.endpoint_id,
                        "request_id": request_id,
                        "status": "timeout",
                        "elapsed_s": elapsed_to,
                        "error": f"Timed out after {elapsed_to}s (limit {timeout_s:.0f}s)",
                    }
                raise RuntimeError(f"Queue event stream ended before Completed status (request_id={request_id})")
            result = handler.get()
        except Exception as exc:
            err_text = str(exc)
            print(f"[{spec.key}] Queue result error (request_id={request_id}): {err_text}", file=sys.stderr)
            return {
                "model": spec.key,
                "endpoint_id": spec.endpoint_id,
                "request_id": request_id,
                "status": "result_error",
                "error": err_text,
            }
    finally:
        http_client = client.__dict__.get("_client")
        if http_client is not None:
            try:
                http_client.close()
            except Exception:
                pass

    elapsed = round(time.monotonic() - t0, 1)
    (model_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    glb_url, preview_url = extract_glb_and_preview(spec.key, result)
    glb_path: Path | None = None
    glb_bytes = 0
    if glb_url:
        ext = ".fbx" if urllib.parse.urlparse(glb_url).path.lower().endswith(".fbx") else ".glb"
        glb_path = model_dir / f"{out_dir.name}_{spec.key}{ext}"
        try:
            glb_bytes = download_file(glb_url, glb_path)
            print(f"[{spec.key}] Saved {glb_path.name} ({glb_bytes / (1024 * 1024):.2f} MB) in {elapsed}s")
        except Exception as exc:
            err_text = str(exc)
            print(f"[{spec.key}] GLB download failed (request_id={request_id}): {err_text}", file=sys.stderr)
            return {
                "model": spec.key,
                "label": spec.label,
                "endpoint_id": spec.endpoint_id,
                "request_id": request_id,
                "status": "download_error",
                "elapsed_s": elapsed,
                "error": err_text,
                "glb_url": glb_url,
            }
    else:
        print(f"[{spec.key}] Completed in {elapsed}s, but no GLB URL found in response (see result.json)", file=sys.stderr)

    preview_path: Path | None = None
    if preview_url:
        preview_ext = _preview_extension_from_url(preview_url)
        preview_path = model_dir / f"preview{preview_ext}"
        try:
            download_file(preview_url, preview_path)
        except Exception as exc:
            print(f"[{spec.key}] Preview download skipped: {exc}", file=sys.stderr)
            preview_path = None

    return {
        "model": spec.key,
        "label": spec.label,
        "endpoint_id": spec.endpoint_id,
        "request_id": request_id,
        "status": "ok" if glb_path else "no_mesh",
        "elapsed_s": elapsed,
        "glb_path": str(glb_path) if glb_path else None,
        "glb_mb": round(glb_bytes / (1024 * 1024), 2) if glb_bytes else 0.0,
        "preview_path": str(preview_path) if preview_path else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fal.ai Image-to-3D / Multiview-to-3D generations.")
    img_grp = parser.add_mutually_exclusive_group(required=True)
    img_grp.add_argument("--image", help="Path to single local reference image (JPG/PNG/WEBP).")
    img_grp.add_argument(
        "--images",
        nargs="+",
        help="2 to 4 local turnaround reference images in strict order: front left [back [right]] (for tripo_mv / hunyuan36_mv).",
    )
    parser.add_argument("--slug", required=True, help="Output folder/file slug (e.g., gilded_knight).")
    parser.add_argument(
        "--models",
        default="tripo,hunyuan,rodin,meshy",
        help=f"Comma-separated model keys from: {', '.join(MODELS.keys())}",
    )
    parser.add_argument(
        "--symmetry",
        choices=["auto", "on", "off"],
        default="auto",
        help="Symmetry hint for Meshy 7.1 (default: auto).",
    )
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Output root directory.")
    parser.add_argument("--timeout", type=float, default=900.0, help="Per-model queue polling timeout in seconds (default: 900.0).")
    parser.add_argument("--dry-run", action="store_true", help="Validate setup and print estimated cost without calling fal.")
    args = parser.parse_args()

    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        print(f"ERROR: --timeout must be finite and > 0, got {args.timeout}", file=sys.stderr)
        return 2

    if args.slug in (".", "..") or not _SAFE_SLUG_RE.fullmatch(args.slug):
        print(
            f"ERROR: Invalid --slug {args.slug!r}. Must match ^[A-Za-z0-9._-]+$ and not be '.' or '..'.",
            file=sys.stderr,
        )
        return 2

    has_key = load_fal_env()

    raw_images: list[str] = list(args.images) if args.images else [args.image]

    image_paths: list[Path] = []
    for p_str in raw_images:
        p = Path(p_str)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if not p.is_file():
            print(f"ERROR: Reference image not found: {p}", file=sys.stderr)
            return 2
        image_paths.append(p)
    image_path = image_paths[0]

    selected_keys = list(dict.fromkeys(m.strip().lower() for m in args.models.split(",") if m.strip()))
    if not selected_keys:
        print(f"ERROR: --models cannot be empty. Valid: {', '.join(MODELS.keys())}", file=sys.stderr)
        return 2
    unknown = [m for m in selected_keys if m not in MODELS]
    if unknown:
        print(f"ERROR: Unknown model key(s): {', '.join(unknown)}. Valid: {', '.join(MODELS.keys())}", file=sys.stderr)
        return 2
    for mv_key in ("tripo_mv", "hunyuan36_mv"):
        if mv_key in selected_keys and not (2 <= len(image_paths) <= 4):
            print(
                f"ERROR: Model '{mv_key}' requires 2 to 4 --images [front, left, back, right], got {len(image_paths)}.",
                file=sys.stderr,
            )
            return 2

    selected = [MODELS[k] for k in selected_keys]
    total_usd = sum(m.estimated_usd for m in selected)
    out_dir = Path(args.out_root) / args.slug

    print(f"FAL_KEY: {'Present' if has_key else 'Absent'}")
    if len(image_paths) == 1:
        print(f"Image  : {image_path}")
    else:
        slot_names = ["front", "left", "back", "right"]
        print("Images :")
        for idx, p in enumerate(image_paths):
            slot = slot_names[idx] if idx < len(slot_names) else f"view{idx}"
            print(f"  [{idx}] {slot:5s} -> {p}")
    print(f"Output : {out_dir}")
    print("Models :")
    for m in selected:
        print(f"  - {m.key:8s} | {m.endpoint_id:42s} | ~${m.estimated_usd:.3f} ({m.pricing_note})")
    print(f"Estimated total: ~${total_usd:.2f}")

    if args.dry_run:
        # Validate SDK import + schema payloads without making any network calls.
        import fal_client  # noqa: F401

        dummy_urls = [f"https://example.invalid/dry-run-{i}.jpg" for i in range(len(image_paths))]
        for m in selected:
            _ = build_arguments(m.key, dummy_urls[0], symmetry=args.symmetry, image_urls=dummy_urls)
        print("DRY RUN OK: fal_client importable, inputs & schemas verified, zero API calls made.")
        return 0

    if not has_key:
        print(
            "ERROR: Fal credentials are Absent. Configure FAL_KEY (or FAL_KEY_ID and FAL_KEY_SECRET) in .env before running live generations.",
            file=sys.stderr,
        )
        return 2

    import fal_client

    out_dir.mkdir(parents=True, exist_ok=True)
    uploaded_urls: list[str] = []
    upload_client = fal_client.SyncClient()
    try:
        for p in image_paths:
            print(f"Uploading reference image ({p.name}) to fal temporary storage ...")
            url = upload_client.upload_file(str(p))
            print(f"Uploaded -> {url}")
            uploaded_urls.append(url)
    finally:
        http_client = upload_client.__dict__.get("_client")
        if http_client is not None:
            try:
                http_client.close()
            except Exception:
                pass
    uploaded_url = uploaded_urls[0]

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as pool:
        fut_to_spec = {
            pool.submit(run_single_model, spec, uploaded_url, out_dir, args.symmetry, uploaded_urls, args.timeout): spec
            for spec in selected
        }
        for fut in concurrent.futures.as_completed(fut_to_spec):
            spec = fut_to_spec[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                print(f"[{spec.key}] Unexpected worker error: {exc}", file=sys.stderr)
                results.append(
                    {
                        "model": spec.key,
                        "label": spec.label,
                        "endpoint_id": spec.endpoint_id,
                        "status": "worker_error",
                        "error": str(exc),
                    }
                )

    results.sort(key=lambda r: selected_keys.index(r["model"]))
    summary = {
        "slug": args.slug,
        "image": str(image_path),
        "images": [str(p) for p in image_paths],
        "uploaded_url": uploaded_url,
        "uploaded_urls": uploaded_urls,
        "estimated_total_usd": round(total_usd, 3),
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for r in results:
        print(
            f"  {r['model']:8s} | {r['status']:12s} | req={r.get('request_id', '-')} | "
            f"{r.get('elapsed_s', 0)}s | {r.get('glb_mb', 0)} MB | {r.get('glb_path') or r.get('error', '')}"
        )
    print(f"Summary saved: {summary_path}")
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
