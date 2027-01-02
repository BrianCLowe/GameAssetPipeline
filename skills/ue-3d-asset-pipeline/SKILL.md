---
name: ue-3d-asset-pipeline
description: >-
  End-to-end 3D game asset generation, deterministic Blender 5.3 topology & PBR
  de-muddying metrology (Gate 1), OptiX polish, and Unreal Engine 5.9 headless
  import + D3D12 GPU G-Buffer/motion verification (Gate 2). Supports fal.ai hero
  models (Tripo H3.1 MV, Hunyuan 3D v3.6 MV) and local RTX 4090 ComfyUI Native 3D
  (Pixal3D bf16). Use when generating hero props, characters, creatures, or stylized
  3D game assets and preparing them for Unreal Engine.
---

# UE 3D Game Asset Pipeline

Reusable 3D asset production pipeline tuned for **RTX 4090 (24 GB)**, **ComfyUI (`C:\ComfyUI`)**, **Blender 5.3**, **fal.ai**, and **Unreal Engine 5.9**.

## 1. Concept Art & 3D-Friendly Reference Rules (Before Any 3D Gen!)

1. **Generate 12 Variations at a Time:** When designing a hero prop or character, generate **12 distinct variations** and present a labeled **4×3 contact sheet** + zoomed **2×2 detail quads** (`#01–#04`, `#05–#08`, `#09–#12`).
2. **Neutral Softbox Studio Lighting:** Avoid hot colored directional key lights or blown-out specular glare — colored bounce light bakes into albedo and confuses material separation and delighting.
3. **Clean Silhouette & Zero Hidden Overhangs:** Keep major forms readable from gameplay camera angles and avoid deep overhanging flaps that bake dark shadow pockets into image-to-3D projections.
4. **Mandatory 3-Stage Multiview Workflow (Good Stage-1 Concept → 1-Page Turnaround Edit → Slice & Upscale):**
   - **NEVER** send a non-symmetrical or figurative asset (creatures, busts, characters, hats, hair, weapons with distinct sides) to Tripo or Hunyuan from a single front image alone.
   - **NEVER** generate a cold 5-pose turnaround from text alone at `1536×864` (eyes end up ~`9×5 px` and distort badly), and **NEVER** generate each angle in isolated separate passes when a single-page turnaround edit can keep them physically consistent.
   - **Exact 3-Stage Pipeline (Headless ComfyUI: always launch `ComfyUI\main.py` with `--disable-auto-launch --listen 127.0.0.1` so no browser tab pops open):**
     1. **Stage 1 — Good First Concept Image (Native 2K `1440×2160` Front A-Pose via `FLUX.3 Klein Base BF16`):** Generate ONE single full-body `0° Front` A-pose portrait at native 2K (`1440×2160`) using **`--variant base`** (`flux3-image-klein-base-bf16.safetensors`, `50 steps`, `CFG 4.0`, negative prompt guarding against crossed/asymmetric eyes, `~116 s` on RTX 4090 — use `--variant distilled` `~22 s` only for rapid rough exploration). Native 2K Base gives razor-sharp centered irises, the flattest neutral studio lighting for 3D delighting, and the cleanest symmetrical A-pose for rigging. Inspect at `1:1` and lock the face/design first.
     2. **Stage 2 — 1-Page Turnaround Sheet Edit (`FLUX.3 Klein Distilled BF16` I2I, `1920×1024` 3-View or `2048×1024` 4-View):** Feed the locked Stage 1 Front concept into `python scripts\run_flux3_character.py --variant distilled --ref <stage1_front.png> --width 1920 --height 1024 --prompt "<turnaround prompt>" --out <sheet.png>` to edit it into a **single 1-page orthographic turnaround sheet** (`Front 0° | Left 90° | Back 180°` at `1920×1024`, `~23 s`, or 4-view at `2048×1024`). **Why a 1-page sheet instead of separate per-angle full-res edits:** in isolated angle edits, models frequently mirror/flip asymmetric silhouettes (e.g., a feathered hat whose feathers point the wrong way on the back view, or a hip pouch/strap swapping sides) because they lose spatial cross-reference across views. Placing all angles in one shared canvas lets self-attention cross-check asymmetry, belt/pouch wrap, garment backs, and height alignment directly inside the working frame. *(For Living → Freshly-Slain Wounded / Old-Graveyard undead variants, apply the I2I edit to the 1-page turnaround sheet so wounds and grime propagate consistently across angles.)*
     3. **Stage 3 — Slice Other Angles & GPU Upscale (`scripts/slice_turnaround_upscale.py`):** Keep the native **Stage 1 Front** (`1440×2160` or `1024×1536`, matching `--front` dimensions) as `01_front.png` (preserving 100% hero face/eye sharpness), automatically slice `Left 90°` and `Back 180°` out of the Stage 2 turnaround using per-row cyclorama segmentation, upscale each sliced angle via local ComfyUI **`4x-UltraSharp.pth`** (`~3–4 s` on RTX 4090, zero hallucination), and re-frame every view onto a matching neutral backdrop (preserving `--front` height/dimensions, widening horizontally only if needed for A-pose arms) whose head-top and foot-sole match Stage 1 Front to the pixel.
   - Verify baseline, height, vertical belt/hem landmarks, and asymmetric `Front <-> Mirrored-Back` consistency across `01_front / 02_left / 03_back` via **Data Optics** (`python scripts\data_optics.py turnaround --front 01_front.png --side 02_left.png --back 03_back.png --strict`) before submitting to `Tripo H3.1 MV` or `Hunyuan 3D MV`.
5. **Original Fictional Likenesses Only:** Never include real actor/celebrity names or copyrighted character names in prompts — describe original period/genre archetypes and inspect outputs at full resolution.
6. **Mandatory Symmetrical A-Pose & Open Eyes for Rigged Characters:** Always generate biped character concepts and 5-pose turnarounds in a clean, symmetrical **A-pose** (arms ~35–45° down from shoulders, palms slightly inward/down, legs slightly apart, clean coat/robe hem — never action-posed or tight T-pose) with **eyes clearly open and visible irises** (never closed/squinting lids) so auto-rigging, gaze/eye materials, and UE 5.9 retargeting stay artifact-free.
7. **Living-First Derivation for Corrupted / Undead Variants (Local RTX 4090 `FLUX.3 Image Klein` + `data_optics.py edit_drift`):** When a character has both a living and an undead/corrupted state, **generate the authentic living character first** (historically grounded, intact dyed clothing — avoid generic grey-rag/footwrap zombie tropes), then **derive pixel-aligned undead/wounded/decayed variants via local `FLUX.3 Image Klein` (`scripts/run_flux3_character.py`)** (`flux3-image-klein-bf16.safetensors` + `qwen3vl_4b_int8_convrot.safetensors` + `flux2-vae.safetensors`, `ReferenceMultiLatent` with `resolution="keep resolution"`, 16 steps, `alpha=16.0` — ~11s T2I and ~16–19s pixel-locked I2I edits at `\$0.00`!), and verify `Anchor_0 <-> Edit_N` pose lock & collateral mutation via `python scripts\data_optics.py edit_drift --before living.png --after undead.png --strict`. This preserves exact identity across Living → Freshly-Slain (wounded) → Old/Graveyard states and lets Living + Freshly-Raised share one rigged UE5 mesh + skeleton with per-instance shader masks.

## 2. 3D Mesh Generation (Cloud Hero vs. Local RTX 4090)

### Default: Tripo H3.1 on fal.ai via `scripts/run_fal_3d.py` (Always Quote Cost First!)

Use `tripo_mv` (or `tripo` for a symmetric prop from one picture) at `$0.60` a model. Its quality is far ahead of local generation, which is only worth using for throwaway drafts.

| Model Flag | Endpoint | Est. Cost | Best For |
| :--- | :--- | :---: | :--- |
| `tripo` | `tripo3d/h3.1/image-to-3d` | `$0.60` | Symmetric props, turned ornaments, fast hero quality |
| `tripo_mv` | `tripo3d/h3.1/multiview-to-3d` | `$0.60` | **Default hero pick** for figurative/non-symmetrical assets (`front,left,back`) |
| `hunyuan` | `fal-ai/hunyuan-3d/v3.1/pro/image-to-3d` | `$0.525` | Fast single-view PBR comparison |
| `hunyuan36` | `hunyuan-3d/v3.6/image-to-3d` | `$1.40` | High-detail single-view 4K PBR |
| `hunyuan36_mv` | `hunyuan-3d/v3.6/image-to-3d` | `$2.00` | High-detail multiview 4K PBR (quote `$2.00` before running!) |
| `rodin` | `fal-ai/hyper3d/rodin/v2.5` | `$0.40` | Budget delighted PBR |
| `meshy` | `fal-ai/meshy/v7.1/image-to-3d` | `$1.20` | 4K geometry comparison |

```powershell
# Always dry-run or confirm exact USD cost before running paid jobs!
python scripts\run_fal_3d.py --images front.jpg left.jpg back.jpg --slug hero_prop --models tripo_mv
# After a timeout or crash, collect the job already paid for (never submits again):
python scripts\run_fal_3d.py --slug hero_prop --resume
```

**For a prop, use `scripts/make_prop.py`:** it runs this step, the prep, Gate 1, the Unreal import and Gate 2 in one command, stops at the first failure, and reuses a paid model when run again. It only shows the cost until `--pay` is added; add that once the project owner has agreed.

```powershell
python scripts\make_prop.py --name barrel --images front.png left.png back.png --height-m 0.9 --uproject "<Game>.uproject"
```

The script runs one model unless `--models` names more, and refuses to start above `--max-usd` (default `$3.00`, which the owner would pay for a clearly better model). Raise the limit only after the project owner has agreed the cost.

### Local Zero-Cost Fallback — ComfyUI Pixal3D bf16 (`1536³`)
- **Diffusion Model:** `pixal3d_bf16.safetensors` (beats `int8_convrot` on fine relief).
- **O-Voxel Resolution:** `1536` (do NOT use `2048` — out of training distribution).
- **RemeshMesh:** `resolution=1280`, `band=1.0`, `fill=40`, `smooth_iters=3`, `qef=False`, `project_back=0.0`.
- **Textures:** Bake `4096²` PBR + Normal from the raw `1536³` decode before decimation.

## 3. Blender 5.3 OptiX Polish & Gate 1 Deterministic Mesh/PBR QA

- Launch batch Blender jobs via `scripts/run_blender.ps1` (routes `OPTIX_CACHE_PATH` out of repo roots). When doing iterative modular kitbashing or hard-surface `bpy` assembly, pair a persistent live **`blender-mcp`** daemon (for `<50 ms` warm edits without cold restarts) with ComfyUI height/displacement stamps + `TextureCraft` smart-materials — never rely on raw `bpy` primitive-stacking alone for organic hero detail.
- **Standard UE Prep:** Auto-level upright, snap sole cleanly to `Z = 0`, verify metric scale (`1.0 m = 100 UU`), verify yaw orientation (`+X` or `+Y` forward per game convention), remove stray floating islands, decimate to `~40k–65k` tris for LOD0, validate glTF 2.0 export (strict 3-texture PBR: BaseColor, ORM, Normal).
- **Always do that prep with `scripts/prep_prop.py`, never with a bare Decimate modifier.** Generated GLBs store separate vertices on each side of every UV seam, so decimating them directly tears the model open along its texture seams. Even on a closed model, the original textures smear across their seams once most triangles are gone. The script welds first, re-bakes the textures from the full-quality source onto a new UV layout, and fails if it opened any edges or the colours no longer match the source:
  ```powershell
  python scripts\prep_prop.py --input raw.glb --out polished_hero.glb --target-tris 65000 --height-m 1.8 --yaw-deg 90
  ```
- **Mandatory Gate 1 Exit Check (`scripts/mesh_qa_inspect.py`) — Run BEFORE Paying for Auto-Rigging or Importing into UE 5.9:**
  ```powershell
  # Intrinsic 3D topology, clay/normal AOVs & PBR de-muddying check:
  python scripts\mesh_qa_inspect.py --input polished_hero.glb --mode auto --out-dir output\qa_hero --strict
  # With 2D Reference / Turnaround Matching Optics (works on transparent PNGs or opaque FLUX.3 studio cycloramas):
  python scripts\mesh_qa_inspect.py --input polished_hero.glb --ref-front 01_front.png --ref-side 02_left.png --ref-back 03_back.png --out-dir output\qa_hero --strict
  # Top and corner pictures too, and features the model must really have (separate wheels, lit lamps, see-through glass):
  python scripts\mesh_qa_inspect.py --input car.glb --front-axis=+X --ref-top top.png --ref-rear-three-quarter rear.png --expect glow,glass,parts:4 --out-dir output\qa_car --strict
  ```
  1. **Check `mesh_qa_report.json` Metrics First:** Must have `status != "FAIL"`, `floating_trash_island_count == 0`, no `TORN_UV_SEAMS` (re-prep from the full-quality source; a torn model cannot be welded shut afterwards), `abs(sole_z_offset_mm) <= 25.0` (`> 5.0` `WARN: SOLE_SLIGHT_Z_OFFSET`, `> 25.0` `FAIL: SOLE_OFF_GROUND_Z`), `baked_ao_mud_correlation < 0.42`, and on `--mode biped` clean cross-section Z-slice loops (`>= 2` leg loops through `upper_thighs_44pct` so webbed thighs never reach the auto-rigger, and `>= 3` loops at `chest_arms_73pct`). Treat `roughness_std < 0.025` as `WARN: FLAT_DUMMY_ROUGHNESS` and bake AO/Curvature roughness in `TextureCraft` before shipping.
  2. **Reference-Matching Telemetry (`reference_views` + `qa_reference_match_strip.png`):** When `--ref-front` / `--ref-side` / `--ref-back` (and optional `--ref-ortho` for strict CAD orthographic projection) are supplied, verify `silhouette_iou >= 0.80` (`< 0.65` `FAIL`), inspect the 10-band horizontal **`z_calipers`** width error table (`Z = 10%..93%`) and **Red (`TRIM INWARD`) / Cyan (`ADD VOLUME`)** diff mask on `qa_reference_match_strip.png` to converge proportions mathematically, and check `interior_crease_alignment` + perceptual CIE `L*a*b*` `chroma_delta_ab <= 18.0`. *(Blender 5.3 Gotcha: `bpy.data.images.load().pixels` already returns `sRGB [0..1]` floats on 8-bit PNG/JPEG byte images where `img.is_float == False` — only apply linear-to-sRGB gamma conversion when `img.is_float == True`.)*
     `--ref-top`, `--ref-front-three-quarter` and `--ref-rear-three-quarter` find their own camera from the picture's outline (`camera_yaw_deg`, `camera_pitch_deg`); give `--ref-top-nose` when both ends of the model look alike from above. On `WARN: REF_*_RAGGED_CUTOUT` the picture's background was not removed cleanly, which is usual for a dark subject on a dark scene: cut it out first (for example with `rembg`) and pass the transparent PNG.
  3. **Surface Optics (`surface_optics`):** `FAIL: PARTS_FACING_INWARDS` and `WARN: BACK_FACES_IN_VIEW` are holes in Unreal with one-sided materials; the message names the object and a point. `UNPAINTED_TEXTURE_IN_VIEW` means triangles whose UVs miss the painted part of the sheet. `WARN: RIPPLED_REFLECTIONS` means glossy panels look wavy in reflections, common on generated models; compare `by_material` with row 4 of the sheet, since engraved or hammered gloss reads high on purpose. Generated models usually have lamps, glass and wheels only painted on, so pass `--expect` whenever the design needs them for real.
  4. **Two-Pass Visual Check on `qa_mesh_aov_strip.png` (`rules/visual-sanity-validation.md`):** Inspect **Row 1 (Raw Clay — no albedo or normal-map camouflage)** and **Row 2 (Shading Normals)** across all 4 angles *before* looking at **Row 3 (Lit PBR)** and **Row 4 (Reflection Stripes: broken bands on a panel are ripple, magenta is a back face)** so projected 2D `FLUX.3` concept-art textures never hide lumpy faces, dents, fused limbs, or seam flips.

## 3.5 Auto-Rigging, UE 5.9 `IKRig` Retargeting & `AnimToTexture` VAT Crowds

- **Pre-Rig Blender 5.3 Prep (CRITICAL before any auto-rigger):**
  - Unparent imported glTF meshes (`parent_clear(type='CLEAR_KEEP_TRANSFORM')`), switch `obj.rotation_mode = 'XYZ'` before Z-yaw fixes (glTF imports default to `QUATERNION`), and **assert `size_X > size_Y * 1.4`** + visually confirm the character faces `-Y` in Blender (`+Z` in glTF) — a 90° sideways mesh causes auto-riggers to map limbs front-to-back.
  - Decimate to `~16k–18k` tris for crowd archetypes (or `~35k–50k` for heroes) and weld seams (`remove_doubles`, `0.0008 m`) so skinning is watertight.
- **Auto-Rigging Split:**
  - **Fastest End-to-End Automated — `fal-ai/meshy/rigging/multi-animation` (`$0.20` base + `$0.12`/clip):** Accepts *any* clean A-pose GLB (Tripo H3.1 MV, Hunyuan, Pixal3D), auto-rigs directly onto `"skeleton_template": "ue5_mannequin"` (`66` bones, `include_fingers: true`), and returns rigged FBX/GLB + up to 10 in-place clips (prefer `_inplace` IDs for VAT crowds!).
  - **Zero-Cost Local Hero / Batch Options:** **AccuRIG** (free Windows GUI exporting to UE5 Manny/Quinn) for hero avatars, or local **Blender 5.3 `ARMATURE_AUTO`** / **UniRig** (RTX 4090) on welded A-pose meshes.
- **One Shared UE 5.9 Motion Library (`IKRig` + `IKRetargeter`):**
  - Target the **UE5 Mannequin** via a single project `IKRig` / `IKRetargeter` so every imported archetype immediately inherits shared clips from **UE5 Game Animation Sample (Fab)**, **Mixamo**, Meshy catalog, and bespoke clips (local RTX 4090 text-to-motion e.g. `HY-Motion`, video-to-mocap, or Blender 5.3 / Cascadeur polish).
- **Tiered Runtime Animation Strategy:**
  - **Hero Avatar:** Full `SkeletalMesh` + **UE 5.9 `ControlRig`** procedural layers (e.g., floating/gliding lean, look-at, deterministic modular segment hover/orbit/pull-back without Chaos physics).
  - **Elites & Officers (~5–20 on screen):** Full `SkeletalMesh` with retargeted combat AnimBP + `FullBodyIK` terrain foot placement.
  - **Swarms & Crowds (100–500+ on screen):** Keep each archetype to **6–8 core `_inplace` clips** (`Idle`, `Walk/Shamble`, `Charge`, `Attack`, `Yield`, `Death`), bake once via UE 5.9 **`AnimToTexture`** (`EAnimToTextureMode::Bone`, `16-bit`, `4 influences`, `UVChannel = 1`, `LightmapIndex = 2` — ~500 KB total VRAM for 600 frames × 67 bones!), wire `MakeMaterialAttributes` → `/AnimToTexture/Materials/MaterialFunctions/MF_BoneAnimation` → `MP_MATERIAL_ATTRIBUTES` (`use_material_attributes = True`, and enable instanced static mesh usage via `MaterialEditingLibrary.set_base_material_usage(mat, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, True)`), and drive `UInstancedStaticMeshComponent` via `UAnimToTextureInstancePlaybackLibrary::BatchUpdateInstancesAutoPlayData` with per-instance random phase offsets.

## 3.6 MetaHuman Resizable Garment Pipeline (Option B: `UChaosOutfitAsset` + `UMetaHumanWardrobeItem`)

End-to-end automated pipeline for turning pose-locked AI-generated garments (Tripo H3.1 MV, Hunyuan, etc.) into UE 5.9 **MetaHuman Creator resizable outfits**:
1. **Export MetaHuman Reference (`scripts/ue_export_metahuman_ref.py`):** Exports `NewMetaHumanCharacter_FullBody` (`168.8 cm` Combined Body+Head on `metahuman_base_skel`) + `mh_landmarks.json` so Stage 1–2 `FLUX.3` turnarounds match exact MetaHuman A-pose arm angles and proportions.
2. **Blender 5.3 Single-Walled Garment Prep & 4-Panel Tailoring UVs (`scripts/prep_metahuman_garment.py`):**
   - **Double-Wall Inner Cavity Peel & Opt-In Mannequin Inpaint:** Raw AI garment GLBs carry a `~7–11 mm` hollow inner wall (`>1M` inner faces) that shatters decimation and UVs. Peel the inner cavity via `KDTree` exterior sky-visibility while preserving 100% original 4K UVs on `OuterHP`; `--inpaint-mannequin` is **opt-in** (pass it for colored garments on dummy mannequins to dilate-inpaint `lum > 0.22` & `sat < 0.145` border texels, and **omit it for white/grey/silver garments** so fabric color is never erased). Use `--vslit-depth-cm` for optional front keyhole V-slit cutting.
   - **Watertight Voxel-CSG Retopo & Contiguous Winding:** Cap a welded copy watertight for `REMESH (mode='VOXEL')` + `SHRINKWRAP`, then cut razor-clean open borders via marching-triangles level-set (`collar` + `V-slit`) and `bmesh.ops.bisect_plane` (`wrist cuffs` + `ankle hem`). **Never flip individual faces (`f.normal_flip()`)** — only flip the shell *globally* if area-weighted outward vote `< 0` (`inconsistent_winding_edge_ratio == 0.0`).
   - **Skin-Coaxial 2-Bone DQS Sleeves, Snug `4.2 mm` Collar Conform & Smooth Drape:** Align sleeves using apples-to-apples `RefBody` vs. `OuterHP` outer arm-skin cylinder centerlines (never internal posterior `upperarm` bone heads); pull hovering collar, V-slit neckline, clavicles, shoulders, and upper trapezius (`z >= 1.18..1.22 m`) inward via $C^2$-continuous quintic `smoothstep5` to a snug `4.2 mm` tailored fit while keeping inward pull `0.0` across the underbust and lumbar spine, paired with an analytical $C^\infty$ glute-bridged posterior drape floor (eliminating floating side-view collar gaps, underbust suction dents, lumbar shelves, and intergluteal wedgies).
   - **4-Panel Dressmaker UVs, Tight-Cage PBR Bake & Clean UE5 FBX Skeleton Export:** Cut geodesic Dijkstra tailoring seams into **4 islands** (`Front`, `Back`, `Left Sleeve`, `Right Sleeve`) with `>= 30 px` mip gutters; Cycles-bake `BaseColor`/`ORM`/`Normal` (`cage_extrusion = 0.012 (Normal) / 0.026 (Diffuse/Roughness)`, clamping `>56°` cross-crease normal hits back to `(0.5, 0.5, 1.0)`); transfer `metahuman_base_skel` weights excluding RBF helper bones; and keep `armature_obj.name == "root"` untouched with **`use_armature_deform_only = False`** before `export_scene.fbx` (Blender imports UE5's top-level `root` bone as `armature_obj`; renaming it `"Armature"` strips `root` and breaks UE 5.9 Interchange bone-tree merging, whereas `use_armature_deform_only = True` drops unweighted RBF bones and triggers `SkinnedMeshSceneProxyDesc.cpp:469` `LeaderPoseComponent` `ensure`s).
   - **Mandatory Gate 1 Garment Data Optics:** Pass both `python scripts\data_optics.py texture --dir <prepped> --mesh <preview.glb> --strict` and `python scripts\data_optics.py mesh --input <preview.glb> --mode garment --ref-body <mh_body.fbx> --garment-style tunic --ref-front ... --ref-side ... --ref-back ... --strict` (`0` flags) before UE 5.9 import.
3. **UE 5.9 Option B Packaging & Matte Fabric Grazing-Fresnel Rule (`scripts/ue_package_metahuman_outfit.py`):**
   - Run with **`-AllowCommandletRendering`**, import `SKM_<Slug>` & `SKM_<Slug>_Sim` (`Nanite = False`), enable `MATUSAGE_SKELETAL_MESH` & `MATUSAGE_CLOTHING` via `MaterialEditingLibrary.set_base_material_usage`, wire classic pins when `r.Substrate == 0` or `UMaterialExpressionSubstrateShadingModels` (`""` output -> `MP_FRONT_MATERIAL`) when `r.Substrate != 0`, and **keep `Specular <= 0.025` on matte woven wool/linen/cotton** (`F0 = 0.002 < 0.02`, `EnvBRDF F90 <= 0.10` — higher `Specular >= 0.20` causes blinding silver-white `85°–90°` overhead grazing Fresnel glare under Lumen Hardware Ray-Traced reflections). Builds `CA_<Slug>` (`/ChaosClothAsset/DF_SkeletalMeshClothTemplate`), resizable `OA_<Slug>` (`/ChaosOutfitAsset/MakeResizableOutfitTemplate`), `WI_<Slug>` (`UMetaHumanWardrobeItem` + `MetaHumanOutfitPipeline`), and runs `unreal.VerifyMetaHumanOutfitClothing`.
4. **Multi-Build 6-Angle Resize & PhysicsDirector Gate 2 (`scripts/ue_verify_metahuman_outfit.py`):**
   - **CRITICAL UE 5.9 `ResizeOutfitTemplate` Rule:** `TargetBody` **must** match the topological scope of `SizedOutfitSource.SourceBodyParts` (Combined Body+Head `CombinedSkelMesh`). Passing a Body-only `USkeletalMesh` (`~140 cm`) against a Combined Body+Head `OutfitAsset` (`168.8 cm`) scrambles RBF correspondence points into exploding spikes.
   - Run `python scripts\data_optics.py ue_gpu --uproject "<Game>.uproject" --asset "<AssetPath>" --strict`; bake cloth weights on `ca_asset` and refresh `oa_asset` **before** `/ChaosOutfitAsset/ResizeOutfitTemplate` via PhysicsDirector (`UPhysicsDirectorAgentSubsystem`) in exact order: `auto_segment_garment_cloth(ca_asset, "Dress")` → `auto_prepare_engine_assets(ca_asset)` → `save_loaded_asset(ca_asset)` → `regenerate_asset_from_dataflow(oa_asset)` *(note: `ue_verify_metahuman_outfit.py` is read-only unless `--cloth-preset <Preset>` is passed)*; then resize across distinct MetaHuman builds (e.g., slender + larger-build female), run `auto_generate_cloth_and_groom_collider` + `run_garment_fit_data_optics` + `run_cloth_settle_delta_optics` + `run_actor_multi_component_data_optics`, and inspect **all 6 angles** (`Front`, `Oblique`, `Side`, `Back`, `Overhead`, `Under-Hem`) + `BodyROM` motion via Two-Pass Visual Validation.

## 3.7 Tier-3 Blind Critic & Stop-Polishing-Garbage Gate (`scripts/blind_critic.py`)

The agent that generated/patched an asset must **never** be its own final visual judge. After Gate 1 (and before paying for rigging, UE packaging, or declaring done), run this order:

1. **Gate 1 mesh / garment optics** — `data_optics.py mesh` (`--mode biped|garment`, `--ref-body`, face/hand ROI strips) → `mesh_qa_report.json`.
2. **Tier-2 learned optics** — `python scripts\data_optics.py character --roi-dir ... --ref-face 01_front.png [--fullbody-pbr fullbody_front_pbr.png]` (`learned_optics.py`: face detection, 106-pt symmetry + eye-aperture/gaze/mouth-tilt appeal metrics, ArcFace identity vs. `01_front.png`, DINOv2 + LPIPS structure, frontal & multi-view `l35`/`r35` DSINE normal-relief + `p90` profile depth sanity, MediaPipe Hands, and optional full-body MediaPipe `PoseLandmarker` limb symmetry & full-body DINOv2) → `learned_optics_report.json` + `qa_learned_face_strip.png`.
3. **Blind critic packet** (free; strips are copied under neutral names, PNG metadata + burned-in status headers stripped, ≤ 4 panels, ≤ 2048 px, leak-scanned; optics digest OFF by default so pixels are judged first):
   ```powershell
   python scripts\blind_critic.py --brief "Lovely medieval noblewoman in a fitted crimson wool tunic dress" --ref-image concept\views\01_front.png `
       --strip qa_learned_face_strip.png --strip qa_garment_fit_optics_strip.png --strip qa_mesh_aov_strip.png --out-dir <neutral_dir>
   ```
   Spawn a **fresh zero-history** subagent with exactly the printed prompt (only `prompt.md`, `verdict_schema.json` and packet images), save its reply, then `python scripts\blind_critic.py ingest --packet <neutral_dir>\blind_critic_packet --verdict reply.json` (rejects invalid JSON, `"looks fine"` vagueness, and SHIP-with-REJECT contradictions — re-ask a fresh critic, never hand-edit the verdict). Optional stateless API: `--backend fal --dry-run` (fal `openrouter/router/vision`; sends only with `--yes-paid`).
4. **Route** — `python scripts\blind_critic.py route --mesh-report mesh_qa_report.json --learned-report learned_optics_report.json --verdict blind_critic_verdict.json --state-file qa_escalation_state.json --max-fix-iterations 2` → exit `0` `SHIP`, `1` `FIX_DOWNSTREAM`, `3` `REJECT_UPSTREAM_REROLL` (also tripped automatically after 2 consecutive downstream fix iterations), `4` `ESCALATE_BLIND_CRITIC` (no/unresolved critic verdict — the builder may never self-certify).

| Triggered Failure Class | Route | Action |
| :--- | :--- | :--- |
| `WORLD_GRID_FALLBACK*` / uncompiled shader, UV-seam normal flip / winding, mip gutter `< 4 px`, `COLLIDER_CAPSULE_INFLATION_HOVER`, `GARMENT_COLLAR_FLOATING_GAP` / `GARMENT_SHOULDER_FLOATING_GAP` / `GARMENT_SKIRT_LAMPSHADE_BALLOON` (intact mesh), clipping, `BAKED_SHADOW_MUD*`, sole/scale/trash cleanup, critic `FIX_DOWNSTREAM` | `FIX_DOWNSTREAM` | Fix programmatically in Blender/UE scripts, re-run Gate 1/2, then a **new** packet + **new** critic (max 2 iterations before escalating to `REJECT_UPSTREAM_REROLL`). |
| `FACE_DETECTION_COLLAPSE`, `FACE_IDENTITY_DRIFT` (FAIL), `HAND_ANATOMY_COLLAPSE`, `BODY_POSE_ANATOMY_COLLAPSE`, face Laplacian lumpiness / 3D asymmetry + `FACE_NORMAL_RELIEF_CAMOUFLAGE` / `FACE_MULTIVIEW_NORMAL_COLLAPSE`, multi-signal Tier-1 face collapse, critic `REJECT_UPSTREAM_REROLL` (conf ≥ 0.4), critic face REJECT corroborated by Tier-1/2 face suspects | `REJECT_UPSTREAM_REROLL` (**dominates** every downstream item) | **HARD STOP** (below). |
| WARN-level face/anatomy tokens only (e.g. `FACE_LANDMARK_ASYMMETRY`, `WEBBED_*`) or clean Tier-1/2 with no critic verdict | `ESCALATE_BLIND_CRITIC` | Never ship on numbers alone — requires a fresh blind-critic verdict. |

**Hard-stop guidance (upstream collapse):** do **not** run more smoothing, sculpt, shrinkwrap, or warp passes on a melted face or fused hands — every hour spent polishing a collapsed generation is wasted. Instead: (a) re-roll the 3D generation, switching model `tripo_mv` ↔ `hunyuan36_mv` (quote cost first); (b) improve the Stage-1 concept / Stage-2 turnaround views (sharper 2K face, cleaner A-pose, consistent back view) and re-run `data_optics.py turnaround`; or (c) for MetaHuman targets, keep a MetaHuman head/body and run the **garment-only** pipeline (§3.6) instead of generating the face.

## 4. Unreal Engine 5.9 Headless Import & Alt Variants

- **Guard:** Always verify `UnrealEditor*` is closed before running `UnrealEditor-Cmd.exe` headless scripts.
- **Nanite Rule for Stylized / Hero Small Props:** Set `Nanite = False` when importing detailed `15k–65k` tri stylized or ornate props so thin horns, plumes, chains, quillons, and fine filigree never collapse in Nanite cluster simplification (and never fall back to dark `0.111` Nanite `WorldGridMaterial` before `MATUSAGE_NANITE` compiles).
- **UE 5.9 Interchange glTF ORM Normal-Detection Trap (`bDetectNormalMapTexture=False`):** On metallic glTF PBR assets (`Metallic ~ 0.85–1.0` stored in ORM's **Blue** channel), UE 5.9's `UInterchangeGenericTexturePipeline` (`pipeline.material_pipeline.texture_pipeline.detect_normal_map_texture`, default `True`) misclassifies blue-dominant ORM maps as `TC_Normalmap` (`BC5`), destroying Metallic and breaking linear ORM samplers. Around scripted `InterchangeManager.import_asset(...)` calls on `/Interchange/Pipelines/DefaultGLTFAssetsPipeline`, temporarily set `detect_normal_map_texture = False`, `flip_normal_map_green_channel = True` (glTF uses OpenGL `+Y` normals), and `mesh_pipeline.build_nanite = False`, restoring defaults in a `finally:` block.
- **Material Shader & Texture Compilation in Headless Python:**
  - Use `-AllowCommandletRendering` (not `-NullRHI`) plus `-DPCVars=Editor.AsyncTextureCompilation=0,r.TextureStreaming=0,r.Streaming.AllowFastForceResident=1`. Without synchronous texture compilation and mip residency (`mat.set_force_mip_levels_to_be_resident(True, True, 30.0, 0, True)` → `FTextureCompilingManager::FinishCompilation`, followed by `MaterialEditingLibrary.get_statistics(mat)` → `FMaterial::FinishCompilation` and component visibility toggle `set_visibility(False/True)` to recreate `FSceneProxy`), same-frame `SceneCapture2D` captures `WorldGridMaterial` or `DefaultTexture` grey-white UV checkerboards (`scripts/ue_gpu_asset_qa.py` enforces this automatically).
  - Wire **both** `MP_FRONT_MATERIAL` (`UMaterialExpressionSubstrateShadingModels`) and classic root pins (`MP_BASE_COLOR`, `MP_METALLIC`, `MP_ROUGHNESS`, `MP_NORMAL`, `MP_AMBIENT_OCCLUSION`) so scripted materials work in both `r.Substrate=1` and `r.Substrate=0` UE 5.9 projects. Prefer direct `UMaterialExpressionTextureSample` (or a 1-drawcall unified PBR atlas) over scripted `UMaterialExpressionTextureSampleParameter2D` nodes whose zeroed `ExpressionGUID` causes `UMaterialInstanceConstant` texture overrides to silently fall back to parent defaults.
- **Color/Faction Alt Variants:** Prefer clean `UMaterialInstanceConstant` variants (e.g., Aged Pewter / Frosted Silver / Obsidian) authored from the real 4K PBR textures over crude flat tint multiplies.
- **Packaging:** Add any new `/Game/<Project>/Art/...` or `/Game/<Project>/VFX/...` folders to `Config/DefaultGame.ini` `DirectoriesToAlwaysCook`.
- **Mandatory Gate 2 Exit Check — UE 5.9 D3D12 GPU G-Buffer & Motion Verification (`scripts/ue_gpu_asset_qa.py`):**
  - Never trust CPU import logs or a single static screenshot alone. After headless UE 5.9 import, material wiring, `IKRetargeter` setup, or `AnimToTexture` VAT baking, run:
    ```powershell
    # Static prop:
    python scripts\ue_gpu_asset_qa.py --uproject "<Game>.uproject" --asset "/Game/Art/Props/SM_HeroProp" --out-dir output\ue_qa_prop --strict
    # Rigged SkeletalMesh + animation motion & skinning-spike proof:
    python scripts\ue_gpu_asset_qa.py --uproject "<Game>.uproject" --asset "/Game/Chars/SK_Guard" --anim "/Game/Anims/AS_Walk" --out-dir output\ue_qa_guard --strict
    ```
  - Verifies zero `WorldGridMaterial` fallback slots (catching missing UE 5.9 Substrate `MP_FRONT_MATERIAL` wiring or `MATUSAGE_NANITE` / `MATUSAGE_SKELETAL_MESH` / `MATUSAGE_INSTANCED_STATIC_MESHES` flags), `0` enclosed interior depth pinholes / glTF UV-seam cracks (`SCS_SceneDepth`), valid Lumen-safe `SCS_BaseColor` albedo ranges, and real multi-phase GPU depth motion (`mean_depth_delta_rms_cm >= 0.20 cm`, `0` cross-limb skinning-spike explosions). Inspect `qa_ue_gpu_strip.png` with the Two-Pass Visual Sanity rule before marking the asset complete. *(UE 5.9 Python Note: on `USceneCaptureComponent2D`, `show_only_actors` is `EditInstanceOnly` and raises `"cannot be edited on templates"` — always call `cap.show_only_actor_components(actor, True)` with `PRM_USE_SHOW_ONLY_LIST`, and use `RTF_RGBA32F`/`RTF_RGBA16F` targets because `KismetRenderingLibrary::ReadRenderTargetRaw*` returns empty on single-channel `RTF_R32F`.)*
- **Modular Characters, MetaHumans & Mesh Seams:** When assembling split `Body` + `Face` + `Outfit` characters, UE 5.6–5.9 `BlendableBody` / Fab MetaHumans, procedural bone/weight tooling, or Chaos Destructible glTF `RootProxy` props, load companion skill **`ue-modular-seams-and-metahuman`**.

## 5. ArtCraft Suite Companion Tools & Agent Data Optics (`scripts/artcraft_qa_inspect.py`)

When the open-source Rust **ArtCraft** apps are installed, pair their headless CLIs / stdio MCP servers with companion skill **`artcraft-data-optics`** (`scripts/artcraft_qa_inspect.py`) so non-visual PBR channels, 3D UV seams, and `24 px` HUD icons get deterministic numerical verification before UE 5.9 import:
- **TextureCraft (`texturecraft-cli` + `--mode texture`):** 3D mesh map baker (`bake`, `bake.log`) and smart-material painter (`textures_export`, `mask.export`). Verify active-UV PBR distributions, `< 4 px` UV-island mip-bleed gutters, unfolded Darboux 3D UV-seam normal jumps (`DirectX -Y` vs `OpenGL +Y`), and active-UV layer mask coverage via `python scripts\artcraft_qa_inspect.py --mode texture --dir <dir> --mesh <model.glb> --strict`.
- **MaterialCraft (`materialcraft-cli` + `--mode material`):** `.sbs` procedural tileable PBR surface generator (`outputs_export` with `pattern: "$(graph)_$(usage)"`). Verify periodic $3 \times 3$ tile-wrap seam continuity, linear dielectric/metal PBR energy bounds, and macro-tiling blotchiness via `python scripts\artcraft_qa_inspect.py --mode material --dir <dir> --strict`.
- **VectorCraft (`vectorcraft-cli` + `--mode vector`):** Resolution-independent SVG/PNG UI icons, map pins, HUD frames, and achievement badges (`export` transparent PNG). Verify artboard margins, visual center-of-mass, dark-HUD & light-parchment WCAG contrast, and `64/32/24 px` silhouette & counter-hole survival via `python scripts\artcraft_qa_inspect.py --mode vector --input <icon.png> --strict`.
- **PhotoCraft (`photocraft-cli`):** Non-destructive layered `.pcraft`/`.psd` compositing for Steam Store capsules, key art, and editable map backdrops (`mcp --gpu`, `render_preview` + Two-Pass visual validation).
