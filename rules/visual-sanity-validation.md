---
trigger: always_on
description: Defeat confirmation bias on 3D character, garment, prop, and UI renders by running a mandatory naive "what shouldn't be there?" whole-frame silhouette, clay-geometry & multi-angle sanity check before verifying target features
---

# Two-Pass Common-Sense Visual Validation

Whenever inspecting diagnostic or showcase screenshots, 3D asset turntables, AOV contact sheets, character/garment deformations, physics renders, or UI captures, **never jump straight to checking only the feature you expected to see**. Run this mandatory two-pass check on every image:

1. **Pass 1 — Naive / Adversarial "What Shouldn't Be There?" Scan (Whole Frame First)**:
   - Look at the entire frame as a skeptical first-time viewer with zero knowledge of the prompt or code you just ran:
     - **Uncamouflaged Geometry First (Raw Clay Before Textured PBR)**: On 3D assets (especially Tripo / Hunyuan / Pixal3D image-to-3D outputs), inspect the **untextured Clay + World-Normal rows** (`scripts/mesh_qa_inspect.py`) *before* looking at the lit PBR row so projected 2D concept-art `BaseColor` never disguises lumpy faces, webbed thighs/armpits, fused fingers, flat reliefs, or stray floating trash crumbs.
     - **Form & Part-Count Plausibility**: Do anatomical forms, garments, and props have the right count, continuity, and proportions (e.g., two distinct breasts under a shirt rather than a third central ridge; smooth organic forms rather than pointy cones, flat box shelves, or unbeveled 90° programmer-art edges)?
     - **Surface & Seam Integrity**: Is there *any* skin/mesh poke-through (even a few pixels), collarbone/neck/wrist seam gap, glTF UV-seam pinhole, blurry low-mip Virtual Texture patch, baked tar-black AO mud in albedo, or fallback `WorldGridMaterial` grey checkerboard anywhere in the frame?
     - **Pose & Bilateral Symmetry Sanity**: Do left and right sides deform plausibly relative to the pose (without cross-limb skinning spikes, candy-wrapper joint collapse, or unintended lopsidedness)?
   - **Multi-Angle & Multi-Pose Coverage for 3D Work**: Never rely on a single `3/4` oblique shot or static A-pose alone. Always inspect **at least two angles** — a **straight-on front** silhouette plus an **oblique/side** view — and verify rigged/VAT characters across active motion phases (`scripts/ue_gpu_asset_qa.py`).

2. **Pass 2 — Target Feature Verification**:
   - Only *after* Pass 1 confirms nothing out-of-place exists anywhere in the frame, verify that the specific target asset, material variant, deformation, lighting mood, or HUD layout reads clearly and accurately.
   - If Pass 1 catches an unexpected artifact, **do not rationalize it away or mark the step done** — diagnose and fix it before completing the task.
