"""
GameAssetPipeline — Free local image-to-3D (Pixal3D in ComfyUI, RTX 4090)

The default way to make a prop: one picture, or front/left/back/right views, in; a textured GLB with
4K colour, metallic/roughness, normal and ambient occlusion out. It costs nothing to run. Use
`scripts/run_fal_3d.py` for hero pieces, where the paid models still look better.

Settings are the ones proven on ChessMatch3's pieces. Do not raise `--resolution` above 1536 (outside
what the model was trained on). Extra views must be level, straight-on pictures: views taken from
slightly above cut horizontal slices across the model.

Licences checked 2026-12-30 for selling the models it makes: Pixal3D, TRELLIS.2, MoGe-2 and BiRefNet
are MIT, NAF is Apache-2.0, and DINOv3 has Meta's own licence, which allows this use but adds
conditions if you hand out the DINOv3 weights themselves. Do not ship any of the weights.

Weights (https://huggingface.co/Comfy-Org/Pixal3D and https://huggingface.co/Comfy-Org/BiRefNet) go in
ComfyUI's `models` folder. A missing one is named before anything runs.

Examples:
  python scripts/run_local_3d.py --image barrel.png --slug barrel --auto-start-comfy
  python scripts/run_local_3d.py --image 01_front.png --left 02_left.png --back 03_back.png --slug guard --auto-start-comfy
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from comfy_url import COMFY_URL_DEFAULT, is_local_comfy_url, normalize_comfy_url
from run_tatami_pbr import (
    _http_get_json,
    is_comfy_alive,
    queue_and_collect,
    start_headless_comfy,
    stop_headless_comfy,
    upload_image_to_comfy,
)

_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SAVE_NODE = "save"

# loader node -> (input name, file)
COMMON_WEIGHTS = {
    "LoadBackgroundRemovalModel": ("bg_removal_name", "birefnet.safetensors"),
    "CLIPVisionLoader": ("clip_name", "dino_v3_L_naf_fp32.safetensors"),
    "LoadMoGeModel": ("model_name", "moge_2_vitl_normal_fp16.safetensors"),
}
SHAPE_VAE = "trellis_2_shape_vae_bf16.safetensors"
TEXTURE_VAE = "trellis_2_texture_vae_bf16.safetensors"


def unet_candidates(multiview: bool) -> list[str]:
    """Best first: the 16-bit weights keep fine relief that the smaller int8 ones lose."""
    stem = "pixal3d_multiview" if multiview else "pixal3d"
    return [f"{stem}_bf16.safetensors", f"{stem}_int8_convrot.safetensors"]


def _choices(base_url: str, node: str, field: str) -> list[str]:
    _, info = _http_get_json(f"{base_url}/object_info/{node}")
    spec = ((info.get(node) or {}).get("input") or {}).get("required", {}).get(field)
    if not spec:
        raise RuntimeError(f"ComfyUI has no `{node}` node with `{field}`. Update ComfyUI to a version with native Pixal3D.")
    if isinstance(spec[0], list):
        return spec[0]
    return (spec[1] or {}).get("options", []) if len(spec) > 1 else []


def pick_weights(base_url: str, multiview: bool) -> str:
    """Return the diffusion model to use, or raise naming every missing file."""
    missing = [f for node, (field, f) in COMMON_WEIGHTS.items() if f not in _choices(base_url, node, field)]
    vaes = _choices(base_url, "VAELoader", "vae_name")
    missing += [f for f in (SHAPE_VAE, TEXTURE_VAE) if f not in vaes]
    installed = _choices(base_url, "UNETLoader", "unet_name")
    unet = next((u for u in unet_candidates(multiview) if u in installed), None)
    if unet is None:
        missing.append(" or ".join(unet_candidates(multiview)))
    if missing:
        raise FileNotFoundError("Missing ComfyUI weights: " + ", ".join(missing))
    return unet


def build_graph(
    views: dict[str, str], unet: str, *, seed: int, resolution: int, faces: int, texture_size: int, slug: str
) -> dict[str, Any]:
    """ComfyUI API graph: views -> structure -> shape -> texture -> remesh, decimate, unwrap, bake -> GLB."""
    g: dict[str, Any] = {}

    def node(key: str, class_type: str, **inputs: Any) -> list[Any]:
        g[key] = {"class_type": class_type, "inputs": inputs}
        return [key, 0]

    birefnet = node("birefnet", "LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors")
    crops: dict[str, list[Any]] = {}
    for name, uploaded in views.items():
        img = node(f"load_{name}", "LoadImage", image=uploaded)
        mask = node(f"mask_{name}", "RemoveBackground", bg_removal_model=birefnet, image=img)
        crops[name] = node(
            f"crop_{name}", "ImageCropToMask", images=img, masks=mask, width=1024, height=1024,
            pad_factor=1.1, grow_mask=0, background="#000000",
        )

    clip = node("dino", "CLIPVisionLoader", clip_name=COMMON_WEIGHTS["CLIPVisionLoader"][1])
    moge = node("moge", "LoadMoGeModel", model_name=COMMON_WEIGHTS["LoadMoGeModel"][1])
    geo = node(
        "moge_run", "MoGeInference", moge_model=moge, image=crops["front"], resolution_level=9, fov_x_degrees=0.0,
        batch_size=4, force_projection=True, apply_mask=True, refine_steps=3,
    )
    fov = node("fov", "MoGeGeometryToFOV", moge_geometry=geo, axis="horizontal", unit="degrees")
    if len(crops) > 1:
        node("cond", "Pixal3DMultiViewConditioning", clip_vision_model=clip, fov=fov, **crops)
    else:
        node("cond", "Pixal3DConditioning", clip_vision_model=clip, image=crops["front"], camera_angle_x=fov)

    model = node("unet", "UNETLoader", unet_name=unet, weight_dtype="default")
    shape_vae = node("shape_vae", "VAELoader", vae_name=SHAPE_VAE)
    tex_vae = node("tex_vae", "VAELoader", vae_name=TEXTURE_VAE)
    cfg_a = node("cfg_a", "CFGOverride", model=model, cfg=1.0, start_percent=0.667, end_percent=1.0)
    rescale_a = node("rescale_a", "RescaleCFG", model=cfg_a, multiplier=0.7)
    model_structure = node("model_structure", "ModelSamplingSD3", model=rescale_a, shift=5.0)
    cfg_b = node("cfg_b", "CFGOverride", model=model, cfg=1.0, start_percent=0.769, end_percent=1.0)
    model_shape = node("model_shape", "RescaleCFG", model=cfg_b, multiplier=0.5)

    def sample(key: str, mdl: list[Any], stage: str, latent: list[Any], seed_: int, steps: int, cfg: float, scheduler: str) -> list[Any]:
        return node(
            key, "KSampler", model=mdl, positive=[stage, 0], negative=[stage, 1], latent_image=latent, seed=seed_,
            steps=steps, cfg=cfg, sampler_name="euler", scheduler=scheduler, denoise=1.0,
        )

    # Step counts are tied to the CFGOverride thresholds above; changing them hollows out dark, glossy parts
    empty = node("empty", "EmptyTrellis2LatentStructure", batch_size=1)
    s0 = sample("sample_structure", model_structure, "cond", empty, seed + 14, 12, 7.5, "normal")
    voxel = node("voxel", "VaeDecodeStructureTrellis2", samples=s0, vae=shape_vae, resolution="32")
    node("shape", "Trellis2ShapeStage", positive=["cond", 0], negative=["cond", 1], voxel=voxel)
    s1 = sample("sample_shape", model_shape, "shape", ["shape", 2], seed, 20, 7.5, "normal")
    node(
        "upsample", "Trellis2UpsampleStage", positive=["shape", 0], negative=["shape", 1], shape_latent=s1,
        vae=shape_vae, target_resolution=resolution,
    )
    s2 = sample("sample_upsample", model_shape, "upsample", ["upsample", 2], seed, 12, 7.5, "simple")
    raw = node("raw_mesh", "VaeDecodeShapeTrellis", samples=s2, vae=shape_vae)
    node("texture", "Trellis2TextureStage", positive=["upsample", 0], negative=["upsample", 1], shape_latent=s2)
    s3 = sample("sample_texture", model, "texture", ["texture", 2], seed + 1, 12, 1.0, "normal")
    colors = node("voxel_colors", "VaeDecodeTextureTrellis", samples=s3, vae=tex_vae, shape_subdivides=["raw_mesh", 1])

    solid = node(
        "remesh", "RemeshMesh", mesh=raw, resolution=1280, sign_mode="solid", **{"sign_mode.fill": 40.0, "sign_mode.qef": False},
        band=1.0, project_back=0.0, fix_poles=False, smooth_iters=3, drop_small_components=0.01, precluster_max_verts=20000000,
    )
    low = node("decimate", "DecimateMesh", mesh=solid, target_face_count=faces, placement_mode="midpoint")
    low = node("smooth", "MeshSmoothNormals", mesh=low, crease_angle=180.0)
    low = node("unwrap", "UnwrapMesh", mesh=low, segmenter="pec", resolution=texture_size, padding=1, weld_distance=0.0002)
    node("bake_color", "BakeTextureFromVoxel", mesh=low, voxel_colors=colors, reference_mesh=raw, texture_size=texture_size)
    # Normals and AO are baked from the raw mesh, which keeps detail the remesh smooths away
    normal = node("bake_normal", "BakeNormalMapFromMesh", low_poly=low, high_poly=raw, resolution=texture_size, cage_distance=0.05, ignore_backfaces=True)
    ao = node("bake_ao", "BakeAmbientOcclusion", low_poly=low, high_poly=raw, resolution=2048, samples=64, max_distance=0.71, strength=1.0, bias=0.01)
    textured = node(
        "apply", "ApplyTextureToMesh", mesh=low, base_color=["bake_color", 0], metallic=["bake_color", 1],
        roughness=["bake_color", 2], occlusion=ao, normal_map=normal,
    )
    final = node("final", "MeshSmoothNormals", mesh=textured, crease_angle=180.0)
    node(SAVE_NODE, "SaveGLB", mesh=final, filename_prefix=f"local3d/{slug}")
    return g


def main() -> int:
    ap = argparse.ArgumentParser(description="Free local image-to-3D with Pixal3D in ComfyUI")
    ap.add_argument("--image", required=True, help="Picture of the object, or its front view")
    ap.add_argument("--left", default="", help="Optional level, straight-on left view")
    ap.add_argument("--back", default="", help="Optional level, straight-on back view")
    ap.add_argument("--right", default="", help="Optional level, straight-on right view")
    ap.add_argument("--slug", required=True, help="Output folder and file name")
    ap.add_argument("--out-root", default=str(Path.cwd() / "output" / "local_3d"), help="Output root directory")
    ap.add_argument("--faces", type=int, default=600000, help="Triangles in the raw model (default: 600000; prep_prop.py makes the game version)")
    ap.add_argument("--texture-size", type=int, choices=[2048, 4096], default=4096)
    ap.add_argument("--resolution", type=int, choices=[1024, 1536], default=1536, help="Voxel resolution (default: 1536)")
    ap.add_argument("--seed", type=int, default=None, help="Repeat a result; a random one is used and recorded otherwise")
    ap.add_argument("--url", default=COMFY_URL_DEFAULT, help="ComfyUI address")
    ap.add_argument("--auto-start-comfy", action="store_true", help="Start headless ComfyUI if it is not running, and stop it afterwards")
    ap.add_argument("--timeout", type=float, default=1200.0, help="Seconds to wait for the model (default: 1200)")
    args = ap.parse_args()

    if args.slug in (".", "..") or not _SAFE_SLUG_RE.fullmatch(args.slug):
        ap.error("--slug may only contain letters, digits, '.', '_' and '-'")
    if args.faces < 1000:
        ap.error("--faces must be >= 1000")
    view_paths = {"front": args.image, "left": args.left, "back": args.back, "right": args.right}
    view_paths = {k: Path(v).resolve() for k, v in view_paths.items() if v}
    for name, p in view_paths.items():
        if not p.is_file():
            print(f"ERROR: {name} view not found: {p}", file=sys.stderr)
            return 2

    out_dir = Path(args.out_root).resolve() / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = normalize_comfy_url(args.url)
    seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 100)
    t0 = time.time()
    proc = None
    try:
        if not is_comfy_alive(base_url):
            if not args.auto_start_comfy or not is_local_comfy_url(base_url):
                raise RuntimeError(f"ComfyUI is not running at {base_url}; start it, or pass --auto-start-comfy for a local one.")
            proc, base_url = start_headless_comfy(base_url, out_dir / "comfyui_headless.log")
        unet = pick_weights(base_url, multiview=len(view_paths) > 1)
        uploaded = {
            name: upload_image_to_comfy(base_url, p, f"local3d_{args.slug}_{name}{p.suffix.lower()}")
            for name, p in view_paths.items()
        }
        graph = build_graph(
            uploaded, unet, seed=seed, resolution=args.resolution, faces=args.faces, texture_size=args.texture_size, slug=args.slug
        )
        print(f"[local3d] {args.slug}: {', '.join(view_paths)} | {unet} | seed={seed}", flush=True)
        glb = out_dir / f"{args.slug}.glb"
        queue_and_collect(base_url, graph, {SAVE_NODE: glb}, timeout_s=args.timeout)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_headless_comfy(proc)

    record = {
        "slug": args.slug, "glb": str(glb), "views": {k: str(v) for k, v in view_paths.items()}, "model": unet, "seed": seed,
        "resolution": args.resolution, "faces": args.faces, "texture_size": args.texture_size, "seconds": round(time.time() - t0, 1),
        "cost_usd": 0,
    }
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[local3d] Saved {glb} ({glb.stat().st_size / 1e6:.1f} MB) in {record['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
