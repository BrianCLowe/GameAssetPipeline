# Agent Data Optics — Full 3-Repo Architecture & Implementation Plan

> **Target Repositories**
> 1. `Solarian-Industries/AgentDataOptics` — Standalone, free Fab-ready UE 5.9+ Editor plugin & pure-C++ core source of truth (**100% native UE C++, zero Python/ML/vendor-GPU dependencies**, runs on any GPU or `-NullRHI` CI)
> 2. `Solarian-Industries/PhysicsDirector` *(formerly `BrianCLowe/PhysicsPainter`)* — Zero-dependency consumer vendoring only the core slices it uses
> 3. `BrianCLowe/GameAssetPipeline` — Blender Gate 1, UE 5.9 Gate 2, optional Tier-2 Learned Optics Python sidecar (CPU or any CUDA/ONNX-capable GPU), Tier-3 Blind Critic workflow, and Agent Skills/Rules
>
> **Scope Note:** Tier 1 (`AgentDataOptics`) is completely self-contained for all Unreal Engine users. Tier 2 (optional open-source Python vision models) lives strictly in `GameAssetPipeline` for 2D-to-3D concept-reference verification and is **not** required by or bundled in the `AgentDataOptics` plugin.

---

## 1. Diagnosis: Why Obviously Bad Assets Still Slipped Through

Agent Data Optics already solves two major failure modes that blind standard coding/3D agents:
1. **CPU / API log blindness** (*"import succeeded, 0 errors"* while UE renders `WorldGridMaterial` checkerboards, frozen `GPUSkinCache` revisions, or broken Substrate pins).
2. **Low-level buffer blindness** (UV-seam normal flips, depth pinholes, tile-wrap cliffs, baked AO shadow mud, and 1-frame PIE pose-copy lag).

However, recent failures exposed **two structurally distinct gaps** that require different solutions:

| Failure Example | Root Cause in Current Stack | Solution Tier |
| :--- | :--- | :--- |
| **Floating / hovering dress** (failing to rest and drape on the body) | **One-sided geometric invariants.** `PhysicsDirector`'s `RunActorMultiComponentDataOptics` silently skips pixel pairs separated by `> 3.5 cm`, erodes 2 px off rims (skipping collars), and only flags `< -0.25 mm` poke-through. `prep_metahuman_garment.py` only logs `min_real_body_clearance_mm`. `mesh_qa_inspect.py --mode garment` inspects the garment without the body. | **Tier 1 (Deterministic Geometry & Physics Optics):** Two-sided zone-stratified clearance bounds, boundary-rim 3D gap metrology, 2D cutaway slices, and pre/post-sim VRAM delta checks. |
| **Lovely noblewoman turned into a deformed monster** | **Resolution starvation + interior-anatomy blindness + agent confirmation bias.** Full-body contact sheets give faces only ~35–55 px vertically. `bilateral_x_symmetry_ratio` in `mesh_qa_inspect.py` checks only bounding-box X extents (`min(abs(bmin.x), abs(bmax.x)) / max(...)`), not actual surface symmetry. Outer silhouette `IoU` ignores melted facial features inside the oval. Finally, asking the same agent that built/patched the asset to perform "naive Pass 1" visual QA fails due to sunk-cost confirmation bias. | **Tier 1 (ROI Auto-Zoom + 3D Surface Symmetry + Glossy Matcap)** + **Tier 2 (Optional Local Frozen Specialist Vision Models -> Floats, in `GameAssetPipeline`)** + **Tier 3 (Context-Isolated Blind Critic + Upstream Re-Roll Gate)**. |

### The 3-Tier Perception Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ TIER 3 — BLIND ADVERSARIAL CRITIC & ESCALATION GATE                          │
│ Context-isolated zero-history VLM critic on focused 1:1 strips               │
│ Routes failures: Fixable Downstream Bug vs. Upstream Generative Collapse     │
└────────────────────────────────────▲─────────────────────────────────────────┘
                                     │ Focused 1:1 strips + JSON summary
┌────────────────────────────────────┴─────────────────────────────────────────┐
│ TIER 2 — OPTIONAL LEARNED OPTICS (GameAssetPipeline Python Sidecar -> Floats)│
│ InsightFace/ArcFace identity & landmarks | DINOv2 + LPIPS on face/bust ROI   │
│ Monocular Normal Prior (DSINE/Lotus) vs. 3D G-Buffer Normal | Hand keypoints │
│ (CPU or any standard GPU; NOT required by the standalone Fab UE plugin)      │
└────────────────────────────────────▲─────────────────────────────────────────┘
                                     │ Tight ROI crops + G-Buffer AOVs
┌────────────────────────────────────┴─────────────────────────────────────────┐
│ TIER 1 — DETERMINISTIC GEOMETRIC, VRAM & PHYSICAL OPTICS (Pure C++ & Python) │
│ Standalone Fab UE 5.9 Plugin: GPUSkinCache / Groom VRAM / Float32 G-Buffers  │
│ Two-sided zone clearance & collar rim gaps | Cutaway slices | Sim delta      │
│ 3D mirrored symmetry, Face Laplacian lumpiness, Glossy Matcap ROI strips     │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Cross-Repo Architecture & Zero-Dependency Vendoring Design

### The Unreal Engine UHT Collision Constraint

Because plugins like `PhysicsDirector` must have **zero plugin dependency** on `AgentDataOptics`—while a user must still be able to enable **both** `PhysicsDirector` and `AgentDataOptics` in the same UE 5.9 project—you **cannot** vendor `USTRUCT` / `UCLASS` / `UENUM` headers verbatim across plugins (UHT reflection names and linker symbols will collide).

### Two-Layer Split in `Solarian-Industries/AgentDataOptics`

1. **Layer A — Pure C++ Core (`Source/AgentDataOpticsCore/Public/ADO/`):**
   - **Zero UHT macros** (`no USTRUCT`, `no UCLASS`, `no UENUM`, `no .generated.h`).
   - **Configurable namespace macro** (`#ifndef ADO_NS` -> `#define ADO_NS AgentDataOpticsCore`, overridden to `PhysicsDirectorADO` when vendored into `PhysicsDirector`).
   - **Feature-sliced headers & `.cpp` units with compile-time opt-in macros**, so a consumer plugin never pulls in unnecessary engine modules:
     - Always-on base modules (`Core`, `Engine`, `RenderCore`, `RHI`, `UnrealEd`, `ImageCore`, `ImageWrapper`, `Json`):
       - `ADO_Types.h` — plain C++ result structs + JSON serialization
       - `ADO_OptionalBackends.h/.cpp` — compile-time/runtime probes for optional Chaos Cloth, Groom, GeometryCollection, and GeometryCache backends
       - `ADO_RhiGuards.h/.cpp` — CPU buffer accessibility guards (`IsMultiSizeIndexContainerCPUAccessible`, etc.), synchronous PSO/VT/Texture compilation & mip-0 residency flush, `PRM_USE_SHOW_ONLY_LIST` capture & float32 G-Buffer readback helpers
       - `ADO_PngStrip.h/.cpp` — pure-C++ 5×7 font, diagnostic heatmap/cutaway/4-panel strip renderer
       - `ADO_SkinCache.h/.cpp` — post-compute `GPUSkinCache` / `FCachedGeometry` VRAM readback, float32 `SCS_SceneDepth`/`SCS_Normal`/`SCS_BaseColor`/`SCS_SceneColorHDR` readback, 8-connected pinhole/slit solver, Substrate albedo & `WorldGridMaterial` checks, triangle fold/edge-stretch/CPU-vs-GPU divergence
       - `ADO_MultiComponent.h/.cpp` — deep Z-stack pixel-owner analysis, modular seam steps, **two-sided clearance & hovering detector**, 3D open-rim clearance
       - `ADO_GarmentFit.h/.cpp` — support-zone vs. free-drape zone stratification, **pre-sim vs. post-sim Chaos Cloth VRAM settle delta** (`ADO_WITH_CHAOS_CLOTH`), 2D orthographic cutaway slice generator
       - `ADO_ContourSymmetry.h/.cpp` — whole-silhouette cross-section peaks, true 3D mirrored-surface symmetry, face ROI auto-zoom camera framing & glossy matcap pass
       - `ADO_SeamDiff.h/.cpp` — modular character / MetaHuman multi-LOD seam differential AOV attribution & baked skin UV-gutter seam audit
       - `ADO_TopologyAudit.h/.cpp` — zero-spawn Stage-0 mesh/garment topology audit
       - `ADO_DeformationDiff.h/.cpp` — pre-vs-post surface deformation diff & ground-truth `UGeometryCache` RMSE (`ADO_WITH_GEOMETRY_CACHE`)
       - `ADO_LodPoseParity.h/.cpp` — Skeletal/MetaHuman corrective-bone & breast LOD pose parity audit
       - `ADO_NaniteOptics.h/.cpp` — Nanite Assembly negative-scale & hidden-shadow VSM audit
     - Optional feature-gated slices:
       - `ADO_WITH_CHAOS_CLOTH` (`ChaosClothAssetEngine`): wired via `ADO_OptionalBackends.h/.cpp` & `ADO_GarmentFit.h/.cpp` (pre-sim vs. post-sim cloth settle delta)
       - `ADO_WITH_GROOM` (`HairStrandsCore`): `ADO_Groom.h/.cpp`
       - `ADO_WITH_GEOMETRY_COLLECTION` (`GeometryCollectionEngine`): `ADO_Destructible.h/.cpp`
       - `ADO_WITH_GEOMETRY_CACHE` (`GeometryCache`): `ADO_DeformationDiff.h/.cpp`
       - Additional standalone plugin slices (opt-in when vendoring): `ADO_LevelGrounding`, `ADO_LocomotionVat`, `ADO_LumenLookdev`, `ADO_UmgHud`, `ADO_NiagaraVfx`

2. **Layer B — Thin UE Editor / Python / MCP Wrapper (`Source/AgentDataOpticsEditor/`):**
   - Lives **only** in the standalone `AgentDataOptics` plugin.
   - Exposes `UAgentDataOpticsSubsystem` (`UEditorSubsystem`), Blueprint/Python `USTRUCT` mirrors of `ADO_Types.h`, UE CLI commandlet runner, MCP tool surface, and optional bridge to invoke `GameAssetPipeline`'s Tier-2 Learned Optics & Tier-3 Blind Critic scripts.

3. **CLI-Driven Vendoring Script (`tools/vendor_ado.py`):**
   - Each consumer plugin records its vendoring config (e.g., `Plugins/PhysicsDirector/ado_vendor.json`) specifying:
     - `namespace`: `"PhysicsDirectorADO"`
     - `dest`: `"Source/PhysicsDirectorEditor/Private/ThirdParty/AgentDataOptics"`
     - `slices`: `["core", "multicomp", "garment", "contour", "groom", "destructible", "seam_diff", "lod_pose_parity", "nanite_optics"]`
     - `update_command`: `python tools/vendor_ado.py --dest "<PhysicsDirector>/Plugins/PhysicsDirector/Source/PhysicsDirectorEditor/Private/ThirdParty/AgentDataOptics" --namespace PhysicsDirectorADO --slices core,multicomp,garment,contour,groom,destructible,seam_diff,lod_pose_parity,nanite_optics,pose_integrity`
   - `vendor_ado.py` copies only those slices, stamps an `ADO_VENDOR_STAMP.json` with upstream commit SHA + file hashes, and supports `--check` for CI/pre-commit drift checks.

---

## 3. Phase 1 — Build `AgentDataOptics` UE 5.9 Plugin (`Solarian-Industries/AgentDataOptics`)

### Repository Layout

```text
AgentDataOptics/
├── AgentDataOptics.uplugin
├── Source/
│   ├── AgentDataOpticsCore/
│   │   ├── AgentDataOpticsCore.Build.cs
│   │   ├── Public/ADO/
│   │   │   ├── ADO_Config.h
│   │   │   ├── ADO_Types.h
│   │   │   ├── ADO_OptionalBackends.h
│   │   │   ├── ADO_RhiGuards.h
│   │   │   ├── ADO_PngStrip.h
│   │   │   ├── ADO_SkinCache.h
│   │   │   ├── ADO_MultiComponent.h
│   │   │   ├── ADO_GarmentFit.h
│   │   │   ├── ADO_ContourSymmetry.h
│   │   │   ├── ADO_SeamDiff.h
│   │   │   ├── ADO_TopologyAudit.h
│   │   │   ├── ADO_DeformationDiff.h
│   │   │   ├── ADO_LodPoseParity.h
│   │   │   ├── ADO_NaniteOptics.h
│   │   │   ├── ADO_Groom.h
│   │   │   ├── ADO_Destructible.h
│   │   │   ├── ADO_LevelGrounding.h
│   │   │   ├── ADO_LocomotionVat.h
│   │   │   ├── ADO_LumenLookdev.h
│   │   │   ├── ADO_UmgHud.h
│   │   │   └── ADO_NiagaraVfx.h
│   │   └── Private/ADO/
│   │       └── (*.cpp mirrors of the above)
│   └── AgentDataOpticsEditor/
│       ├── AgentDataOpticsEditor.Build.cs
│       ├── Public/
│       │   ├── AgentDataOpticsTypes.h          # USTRUCT/UENUM reflection wrappers
│       │   └── AgentDataOpticsSubsystem.h      # UAgentDataOpticsSubsystem (UEditorSubsystem)
│       └── Private/
│           ├── AgentDataOpticsEditorModule.cpp
│           ├── AgentDataOpticsSubsystem.cpp
│           └── Tests/
│               └── AgentDataOpticsTests.cpp
├── tools/
│   └── vendor_ado.py                           # Manifest-based zero-dep core exporter
└── docs/
    └── vendoring-guide.md
```

### Extraction Map from `Solarian-Industries/PhysicsDirector` *(formerly `BrianCLowe/PhysicsPainter`)*

Refactor `Plugins/PhysicsDirector/Source/PhysicsDirectorEditor/Private/PhysicsDirectorAgentSubsystem_DataOptics.cpp` (~5,268 lines) cleanly into `AgentDataOpticsCore`:

| Existing `PhysicsDirector` Method | Destination Core Slice | Notes |
| :--- | :--- | :--- |
| Low-level CPU buffer guards + PNG utilities | `ADO_RhiGuards` + `ADO_PngStrip` | Keep exact UE 5.9 `FMultiSizeIndexContainer`, `FStaticMeshVertexBuffer`, `FSkinWeightVertexBuffer` safety checks. |
| `RunMeshDataOptics` / `ValidateActualRenderedMesh` | `ADO_SkinCache` + `ADO_RhiGuards` | Preserve `RTF_RGBA32F` / `RTF_RGBA16F` readback (never `RTF_R32F`), `PRM_USE_SHOW_ONLY_LIST`, and synchronous texture/shader flush. |
| `RunAnimationDataOptics` / `ValidateActualRenderedAnimation` | `ADO_SkinCache` | Keep multi-frame local focus-frame vertex jump (`mm`) & speed (`cm/s`) tracking. |
| `RunActorMultiComponentDataOptics` | `ADO_MultiComponent` + `ADO_GarmentFit` | Upgrade with Phase 2 two-sided clearance & hovering metrics. |
| `RunContourAndSymmetryDataOptics` | `ADO_ContourSymmetry` | Upgrade with Phase 3 true 3D surface mirror symmetry + face ROI auto-zoom. |
| `InspectGroomDataOptics` | `ADO_Groom` (`ADO_WITH_GROOM`) | Keep Niagara strand VRAM readback + headgear poke-through + differential hair pass. |
| `RenderDataOpticsDiagnosticStrip` + `CaptureFullDetailShowcaseScreenshot` | `ADO_PngStrip` + `ADO_RhiGuards` | Keep `bCastContactShadow = false` option and neutral lookdev camera framing. |
| `InspectDomainDataOptics` (`Deformable`, `Destructible`, `Muscle`, `HairPhysicsDirectorComponent`) | **Split:** generic `Destructible` / `GeometryCache` metrics go to `ADO_Destructible` / `ADO_DeformationDiff`; `PhysicsDirectorRuntime`-specific component hooks stay in `PhysicsDirector` and call `ADO_RhiGuards` / `ADO_SkinCache` primitives. | Keeps `AgentDataOptics` 100% independent of `PhysicsDirectorRuntime`. |

### Phase 1 Exit Gate
- `AgentDataOptics.uplugin` compiles cleanly on UE 5.9 Win64 (`Development Editor`) with zero warnings and zero `.uasset` dependencies.
- Ported UE Automation Tests (`AgentDataOpticsTests.cpp`, ported from `PhysicsDirectorDataOpticsTests.cpp`) pass via `UnrealEditor-Cmd.exe ... -ExecCmds="Automation RunTests AgentDataOptics;Quit"`.

---

## 4. Phase 2 — Fix the Floating Dress & Drape Blind Spot (Two-Sided Garment Optics)

### 4.1 UE C++ Core Changes (`ADO_MultiComponent` & `ADO_GarmentFit`)

1. **Remove the Silent `3.5 cm` Discard & Track Full Clearance Distribution:**
   In `RunActorMultiComponentDataOptics` (originally `PhysicsDirectorAgentSubsystem_DataOptics.cpp` lines 3830–3860):
   - Replace `if (FMath::Abs(Di - Do) > 3.5f) continue;` with a configurable `MaxLayerSearchDepthCm` (default `25.0f`, filtering out only background / opposite-side limbs via normal alignment `Dot(N_in, N_out) > 0.15f`).
   - Expand `FDataOpticsLayerPairMetric` / `ADO::FLayerPairMetric` with:
     - `MinScreenSpaceClearanceMm` (existing — catches poke-through `< -0.25 mm`)
     - `P50ScreenSpaceClearanceMm`, `P90ScreenSpaceClearanceMm`, `P95ScreenSpaceClearanceMm`, `MaxScreenSpaceClearanceMm`
     - `HoveringFloatingPixelCount` (pixels in load-bearing support zones exceeding zone upper bound)
     - `WorstFloatingWorldLocation` (`FVector`, marked in **magenta** on the diagnostic strip alongside **red** poke-through pixels)

2. **Zone-Stratified Gravity / Support-Zone Bounds:**
   Classify garment vertices/pixels using body skeleton bone heights (or normalized body Z fractions when unrigged):
   - **Support Zones (must sit *on* the body):**
     - `collar_rim` (open boundary ring around neck/clavicles): `min >= 1.5 mm`, `p95 <= 12.0 mm`
     - `shoulders` (upper deltoid/acromion/clavicle top): `min >= 2.0 mm`, `p90 <= 14.0 mm`
     - `upper_back` / `upper_chest`: `min >= 2.0 mm`, `p90 <= 18.0 mm` (`fitted`) / `<= 20.0 mm` (`tunic`)
   - **Tailored Ease Zones:**
     - `bust`, `underbust`, `underarm_side`, `sleeves` (upperarm/forearm: `min >= 2.0 mm`, `p90 <= 25.0 mm` fitted; relaxed per `--garment-style`), and `waist_hips` (`min >= 2.0 mm`, `p90 <= 35.0 mm` fitted; relaxed per `--garment-style`)
   - **Free-Drape Zones (allowed wide positive clearance, checked for gravity hang):**
     - `skirt_drape` (below hip line): `min >= 2.0 mm`, plus **radial-flare monotonicity / gravity-plumb check** (flags rigid horizontal "lampshade" ballooning or upward-curled hems).

3. **3D Open-Boundary Rim Clearance (Eliminating the 2 px Erosion Blind Spot):**
   Because screen-space G-Buffer comparison erodes 2 px inward from the garment silhouette, hovering necklines and wrist cuffs never get checked there. Add a direct **3D VRAM boundary-ring check** in `ADO_GarmentFit`:
   - Identify open boundary loops on the garment (`WeldedEdgeTriCount == 1`) classified into `collar`, `left_cuff`, `right_cuff`, `hem`.
   - Query each boundary vertex against the underlying body's post-skinning VRAM triangle BVH to compute exact signed clearance (`min`, `p50`, `p95`, `max`) per rim.

4. **Pre-Sim vs. Post-Sim Chaos Cloth Settle Delta (`RunClothSettleDeltaOptics`):**
   Catches UE-specific cloth failures that Blender Gate 1 cannot see:
   - Capture garment + body VRAM positions at **Frame 0 (bind/reset)** and **Frame N (post-settle, e.g., `t = 0.5 s` under gravity)**.
   - Compute:
     - `SupportZoneInflationDeltaMm`: if shoulder/collar clearance *increases* by `> +8 mm` after simulation starts -> **FAIL (`COLLIDER_CAPSULE_INFLATION_HOVER`)** (oversized `FKSphylElem` pushing cloth off the shoulders).
     - `FreeDrapeGravitySagMm`: if unpinned skirt/hem vertices move `< 2.0 mm` under gravity -> **WARN/FAIL (`FROZEN_RIGID_CLOTH_SIM`)**.
     - `PostSimPokeThroughVertCount`: catches cloth slipping through thin body colliders after settling.

### 4.2 `GameAssetPipeline` Python & Blender Changes

1. **`scripts/mesh_qa_inspect.py` (`--mode garment --ref-body <path>`):**
   - Add optional `--ref-body` flag accepting the MetaHuman/character body `.fbx` or `.glb`.
   - Compute exact 3D BVH signed clearance from every garment vertex to `ref_body`, broken down by anatomical zone (`collar_rim`, `shoulders`, `upper_chest`, `upper_back`, `bust`, `underbust`, `underarm_side`, `sleeves`, `waist_hips`, `skirt_drape`) with `min`, `p50`, `p90`, `p95`, `max` in `mesh_qa_report.json`.
   - Add strict FAIL/WARN rules:
     - `GARMENT_BODY_POKE_THROUGH` (`> 0.5%` verts `< 0 mm` or `>= 3` verts `< -1.0 mm`; `0 <= min < 1.0 mm` emits `WARN: GARMENT_CONTACT_TOO_TIGHT`)
     - `GARMENT_COLLAR_FLOATING_GAP` (`collar_rim_p95 > 12.0 mm`)
     - `GARMENT_SHOULDER_FLOATING_GAP` (`shoulders_p90 > 14.0 mm`)
   - Emit **`qa_garment_fit_optics_strip.png`** ("Tailor's Cutaway + Gap Heatmap Strip"):
     - **Row 1 (2D Orthographic Cutaway Slices):**
       1. Mid-sagittal `Y-Z` slice (`X = 0`, showing neck/collar/sternum/spine/glute gap)
       2. Lateral shoulder `Y-Z` slice (`X = ±sh_x`, showing shoulder cap/deltoid contact vs. hover)
       3. Coronal `X-Z` slice (`Y = spine_mid`, showing shoulder slope, armpits, waist, skirt drape)
       4. Horizontal `X-Y` rings stacked at Collar, Bust, and Waist
       - Body rendered filled dark grey; Garment rendered as a bright 2 px contour with exact `mm` gap ticks at worst contact/hover points.
     - **Row 2 (3D Signed-Distance Clearance Heatmap across Front / Side / Back / Overhead):**
       - Color scale: **Red** (`< 0 mm` poke-through), **Green** (`2–12 mm` tailored contact), **Yellow** (`12–30 mm` ease), **Magenta** (`> 30 mm` hover on a support zone; muted cyan on free-drape skirt).

2. **`scripts/prep_metahuman_garment.py`:**
   - Extend `conform_collar_and_enforce_clearance` return dict in `garment_prep_report.json` to emit per-zone `min / p50 / p90 / p95 / max` clearances and `collar_rim_p95_mm` (replacing the single `min_real_body_clearance_mm` scalar).

3. **`scripts/ue_verify_metahuman_outfit.py`:**
   - Invoke the upgraded `RunActorMultiComponentDataOptics` + `RunClothSettleDeltaOptics` across both `slender_female` and `large_female` builds and enforce `--strict` failure on support-zone hovering or collider inflation.

### Phase 2 Exit Gate
- Synthetic unit test & real-asset regression test on **last night's bad floating dress**:
  - Floating dress **FAILS** deterministically in both Blender Gate 1 (`qa_garment_fit_optics_strip.png` shows magenta hover + cutaway gap) and UE Gate 2 (`HoveringFloatingPixelCount > 0` / `COLLIDER_CAPSULE_INFLATION_HOVER`).
  - Conformed, properly draped dress **PASSES** with `0` poke-through and `collar_rim_p95 <= 12 mm`, `shoulders_p90 <= 14 mm`.

---

## 5. Phase 3 — Solve "Noblewoman vs. Deformed Monster" (ROI Auto-Zoom + Tier-2 Learned Optics)

### 5.1 Tier-1 High-Res Anatomical ROI & True 3D Symmetry (`mesh_qa_inspect.py` + `ADO_ContourSymmetry`)

1. **Landmark-Driven ROI Auto-Zoom Cameras:**
   Whenever `--mode biped` (Blender Gate 1) or a character `SkeletalMesh` (UE Gate 2) is inspected, automatically render dedicated **`512×512` tight close-up crops** (in addition to full-body turntables):
   - **Face ROI** (centered on head bone or top `83%–100%` of height): `Front 0°`, `3/4 Left +35°`, `3/4 Right -35°`, `Profile 90°`.
   - **Hands ROI** (centered on `hand_l`/`hand_r` or arm tips when visible).
   - **Collar/Bust ROI** (for dressed characters).

2. **Glossy Dark-Studio Matcap / Zebra-Stripe Pass on Face ROI:**
   - Add a **Glossy Specular Matcap** row (`Base Color = (0.18, 0.19, 0.21)`, `Roughness = 0.14`, sharp studio reflection strips) alongside Raw Clay and Lit PBR in `qa_face_roi_strip.png`.
   - Subtle lumpy AI clay, asymmetrical cheeks, collapsed eye sockets, and pinched noses that hide in matte clay become glaringly obvious in glossy reflection contours.

3. **Replace BBox-Only `bilateral_x_symmetry_ratio` with True 3D Mirrored-Surface Symmetry & Lumpiness:**
   In `scripts/mesh_qa_inspect.py`:
   - Keep `bbox_x_symmetry_ratio` for legacy reference, and add true BVH-based **3D mirrored-surface symmetry**: reflect sampled vertices `(x, y, z) -> (-x, y, z)` and query nearest surface distance on the original BVH:
     - `face_3d_symmetry_p95_mm` (`fail: > 4.0 mm`, `warn: > 2.0 mm` on symmetric A-pose heads — catches melted eyes/jaws/noses)
     - `body_3d_symmetry_p95_mm`
   - Add **Face Skin Laplacian Lumpiness** (`face_laplacian_roughness_p90`): measures high-frequency discrete mean-curvature jitter over cheek/forehead/chin regions (flags melted/blobby AI sculpts even when symmetric).

### 5.2 Optional Tier-2 Learned Optics Sidecar (`scripts/learned_optics.py` & `data_optics.py character`)

Build an optional standalone Python module inside `GameAssetPipeline` invoked via `python scripts/data_optics.py character ...` (optionally run as a persistent local FastAPI worker on `127.0.0.1` so model weights stay warm across runs, taking `< 250 ms` per check on GPU or a few seconds on CPU). This sidecar is completely decoupled from the standalone `AgentDataOptics` UE plugin.

#### Model Stack (Frozen, Deterministic Inference — CPU or Any Standard GPU)

| Lens Metric | Model / Library | Inputs | What It Catches |
| :--- | :--- | :--- | :--- |
| **Face Recognizability & Landmarks** | `insightface` (`buffalo_l` RetinaFace + 106-pt 2D/3D landmarks) | Tight `512×512` 3D Face Front + 3/4 (both PBR and Glossy Matcap) | Deformed/monstrous faces tank detection score (`det_score < 0.70`) or fail landmark fit outright; checks eye-line roll (`deg`), inter-pupillary ratio, nose/mouth midline offset, and eye-to-mouth proportion error vs. canonical human priors & vs. 2D reference. |
| **Identity Preservation vs. 2D Reference** | `insightface` `ArcFace` 512-d embedding cosine similarity | Locked Stage-1 `01_front.png` face crop vs. 3D Front PBR face crop | Catches *"lovely noblewoman in 2D -> wax gargoyle / completely different person in 3D"*. |
| **Semantic Structural Similarity** | `DINOv2` (`vit_base_patch14_dinov2` patch cosine) + `LPIPS` (Alex/VGG) | Aligned `512×512` Face & Upper-Bust crops (`2D Ref` vs. `3D PBR`) | Catches uncanny interior deformations (melted eyelids, warped lips, fused collar details) that pass outer silhouette `IoU`. |
| **Geometry-vs-Texture Camouflage Check** | Monocular normal prior (`DSINE` or `Lotus` on 2D `01_front.png` face crop) vs. actual 3D G-Buffer `WorldNormal` face crop | 2D Ref Face crop + 3D Face `WorldNormal` AOV | Computes angular error (`mean_deg`, `p90_deg`) between *expected* facial normal relief from the 2D portrait and *actual* 3D mesh normal relief — mathematically catches flat/lumpy geometry disguised by projected 2D albedo. |
| **Hand & Finger Sanity** | `mediapipe` Hands (or `WiLoR`) | Tight `512×512` Left/Right Hand ROI crops | Flags fused mitten blobs, missing/extra finger structure, or broken wrist angles before auto-rigging. |

#### Output Contract (`learned_optics_report.json` + `qa_learned_face_strip.png`)
- Emits deterministic floats + clear `PASS / WARN / FAIL` flags (`FACE_DETECTION_COLLAPSE`, `FACE_IDENTITY_DRIFT`, `FACE_LANDMARK_ASYMMETRY`, `FACE_DINO_STRUCTURE_MISMATCH`, `FACE_NORMAL_RELIEF_CAMOUFLAGE`, `HAND_ANATOMY_COLLAPSE`).
- Renders a clean, un-shrunk `1536×512` side-by-side comparison strip: `[2D Ref Face + Landmarks | 3D Glossy Matcap Face + Symmetry Error | 3D PBR Face + Landmarks & Scores]` — directly feeding Tier 3.

#### Empirical Calibration Step (Mandatory Before Locking Thresholds)
Do **not** hard-code arbitrary thresholds on day one:
1. Assemble a small local calibration folder (`output/optics_calibration/`) with:
   - **5+ known-good assets** (MetaHuman faces, approved stylized/realistic hero characters, properly draped garments)
   - **5+ known-bad assets** (including last night's deformed face / floating dress failures and prior rejected Tripo/Hunyuan meshes)
2. Run `learned_optics.py` + `mesh_qa_inspect.py` across the whole corpus and print the score distributions (`good` vs. `bad`) to set `WARN` / `FAIL` thresholds with clean separation margin.

---

## 6. Phase 4 — Tier-3 Blind Adversarial Critic & "Stop Polishing Garbage" Escalation Gate

### Why Rules Alone Aren't Enough
`rules/visual-sanity-validation.md` already instructs agents to run a naive Pass 1 scan, but an agent with 20 tool calls of fix history in its context window suffers heavy sunk-cost confirmation bias.

### Implementation (`scripts/blind_critic.py` + Rule/Skill Updates)

1. **Context-Isolated Critic Runner (`scripts/blind_critic.py` / Subagent Protocol):**
   - Spawns a **fresh, zero-history vision evaluation** (via clean subagent or stateless API call) that receives **only**:
     - The original plain-language art brief (e.g., *"Lovely medieval noblewoman in a fitted crimson wool tunic dress"*),
     - The locked 2D Stage-1 reference image,
     - Focused, native-resolution diagnostic strips (max 3–4 panels per image, **never** a shrunken 12-tile mega-grid):
       - `qa_learned_face_strip.png` (`[2D Ref Face | 3D Glossy Matcap | 3D PBR Face]`)
       - `qa_garment_fit_optics_strip.png` (`[Cutaway Slices | Gap Heatmap]`)
       - `qa_mesh_aov_strip.png` (Raw Clay + PBR full-body views)
     - **Zero** code, **zero** prior fix narrative, and **zero** hint of which asset version this is.
   - Enforces a structured JSON verdict with falsifiable questions:
     - `face_appeal_and_anatomy`: `PASS | REJECT` + specific observations on eyes, nose, mouth, cheeks, jawline, skin lumpiness
     - `garment_contact_and_drape`: `PASS | REJECT` + explicit list of any floating/hovering gaps, clipping, or rigid lampshade artifacts
     - `reference_fidelity`: `PASS | REJECT` + biggest deviation from 2D concept
     - `player_ship_verdict`: `SHIP | FIX_DOWNSTREAM | REJECT_UPSTREAM_REROLL`

2. **"Stop Polishing Garbage" Escalation Gate:**
   Update `rules/visual-sanity-validation.md`, `rules/data-optics-planning.md`, and `skills/ue-3d-asset-pipeline/SKILL.md` with an explicit failure-routing table so agents stop grinding Blender smoothing/warp passes on fundamentally collapsed AI meshes:

   | Triggered Failure Class | Routing Action |
   | :--- | :--- |
   | **Downstream Pipeline Bug:** `WORLD_GRID_FALLBACK`, UV-seam normal flip, mip gutter `< 4 px`, `COLLIDER_CAPSULE_INFLATION_HOVER`, `GARMENT_COLLAR_FLOATING_GAP` (with intact mesh), `BAKED_SHADOW_MUD` | **Fix programmatically** in Blender/UE scripts and re-run Gate 1/2. |
   | **Upstream Generative Collapse:** `FACE_DETECTION_COLLAPSE`, `FACE_IDENTITY_DRIFT` below calibration floor, `face_laplacian_roughness` high + `FACE_NORMAL_RELIEF_CAMOUFLAGE`, or Blind Critic returns `REJECT_UPSTREAM_REROLL` on anatomy/likeness | **HARD STOP on downstream polishing.** Do not smooth/sculpt-hack the broken mesh. Re-roll upstream 3D generation (switch model `tripo_mv` <-> `hunyuan36_mv`, improve Stage-1/2 turnaround views) or swap to MetaHuman head + garment-only pipeline. |

---

## 7. Phase 5 — Re-Vendor Core into `Solarian-Industries/PhysicsDirector` & Co-Existence Verification

1. Add `Plugins/PhysicsDirector/ado_vendor.json` documenting the exact slices `PhysicsDirector` uses (`core`, `multicomp`, `garment`, `contour`, `groom`, `destructible`, `seam_diff`, `lod_pose_parity`, `nanite_optics`) under `namespace: "PhysicsDirectorADO"`.
2. Run `python tools/vendor_ado.py --dest "<PhysicsDirector>/Plugins/PhysicsDirector/Source/PhysicsDirectorEditor/Private/ThirdParty/AgentDataOptics" --namespace PhysicsDirectorADO --slices core,multicomp,garment,contour,groom,destructible,seam_diff,lod_pose_parity,nanite_optics,pose_integrity`.
3. Refactor `PhysicsDirectorAgentSubsystem_DataOptics.cpp` to become a thin adapter (~500–800 lines instead of 5,268 lines):
   - Keeps every existing `UPhysicsDirectorAgentSubsystem` Blueprint/Python method signature (`RunMeshDataOptics`, `RunAnimationDataOptics`, `RunActorMultiComponentDataOptics`, `RunContourAndSymmetryDataOptics`, `InspectGroomDataOptics`, `InspectDomainDataOptics`, `RenderDataOpticsDiagnosticStrip`) backward-compatible.
   - Delegates core GPU readback, two-sided garment clearance, cutaway strips, seam differential, and contour/symmetry math to `PhysicsDirectorADO::*`.
   - Keeps `PhysicsDirectorRuntime`-specific domain probes (`DeformablePhysicsComponent`, `MusclePhysicsComponent`, `HairPhysicsDirectorComponent`) inside `PhysicsDirector`.
4. **Co-Existence & Zero-Dependency Verification:**
   - **Test A (Zero-Dep Build):** Build a clean UE 5.9 project with **only** `PhysicsDirector` enabled (`AgentDataOptics` absent). Verify compilation + `PhysicsDirector.DataOptics.*` automation tests pass.
   - **Test B (Side-by-Side Co-Existence Build):** Build a UE 5.9 project with **both** `PhysicsDirector` and `AgentDataOptics` enabled simultaneously. Verify zero UHT reflection collisions, zero duplicate linker symbols, and both test suites pass.

---

## 8. Execution Order & Verification Checklist

Execute in this dependency order on any UE 5.9 + Blender development environment:

### Milestone 1 — Calibration Corpus First (Ground Truth Before Code)
- [x] Collected 34 known-good and known-bad garments & characters (11 garment cases including regenerated Dec-16 floating-collar v2 & pre-fix v1 builds + fixed v3 + cross-body unresized + synthetic controls; 17 realistic character cases including 5 clean MetaHuman/Lyra controls + 11 deformed/melted/lumpy/blobby/collapsed/flat-camouflage faces + raw faceless Tripo mannequin; 6 stylized character cases including Pixar/anime/heroic clean controls + stylized monster/melt/flat-mask failures) in `output/optics_calibration/` with reproducible generators in `scripts/calibration/` (`make_stylized_variants.py` included).
- [x] Recorded ground-truth labels (`expected_verdict`, `known_defects`, `label_source`, `evidence`) in `scripts/calibration/manifest.json` (mirrored to `output/optics_calibration/manifest.json`).

### Milestone 2 — GameAssetPipeline Tier-1 Garment Fit + Cutaway Lens (Fastest Win)
- [x] Implemented `--ref-body`, `--body-landmarks`, `--garment-style`, zone-stratified two-sided clearance (`min/p10/p50/p90/p95/max`), direct 3D open-boundary rim clearance, skirt gravity checks, and `qa_garment_fit_optics_strip.png` (`scripts/garment_fit_optics.py`, `scripts/optics_draw.py`, wired into `scripts/mesh_qa_inspect.py`).
- [x] Emitted per-zone clearance percentiles, `collar_rim_p95_mm`, and final `qa_garment_fit_optics_strip.png` in `scripts/prep_metahuman_garment.py`, and upgraded `scripts/ue_verify_metahuman_outfit.py` to `PhysicsDirectorAgentSubsystem` (`run_garment_fit_data_optics`, `run_cloth_settle_delta_optics`, hover metrics, `--strict`).
- [x] **Verify:** `python scripts/data_optics.py mesh --mode garment --input <bad_floating_dress.glb> --ref-body <mh_body.fbx> --garment-style tunic --strict` exits `1` (`FAIL`, collar rim p95 `53.7 mm`, cutaway highlights magenta hover); conformed dress exits `0` (`PASS`, collar rim p95 `4.9 mm`, `0` poke); 11/11 garment corpus accuracy; live UE 5.9 D3D12 (`-AllowCommandletRendering`) run of `scripts/ue_verify_metahuman_outfit.py --strict` caught real MetaHuman resize floating shoulders (`slender_female` collar p90 `44.5 mm`, shoulder p90 `60.75 mm`, `3,578` hover verts) and exited `1` with 4-panel Tailor's Cutaway PNGs.

### Milestone 3 — GameAssetPipeline ROI Auto-Zoom + Optional Tier-2 Learned Optics
- [x] Added Face/Hand/Collar ROI auto-zoom (`512x512` tiles + `roi_manifest.json`), Glossy Dark-Studio Matcap row (`qa_face_roi_strip.png`, `qa_hand_roi_strip.png`), true 3D mirrored-surface BVH symmetry, depth-mirror symmetry, and curvature-invariant biharmonic + umbrella skin lumpiness (`scripts/character_roi_optics.py`, wired into `scripts/mesh_qa_inspect.py`).
- [x] Set up reproducible GPU/CPU Python venv (`scripts/setup_learned_optics.ps1`, `scripts/requirements-learned-optics.txt`, `.venv-optics` with `torch+cu130`, `onnxruntime-gpu` CUDA, `insightface` `buffalo_l`, `timm` DINOv2, `lpips`, `mediapipe` Hands, and `DSINE` normal prior) and implemented `scripts/learned_optics.py` (with `--serve` warm FastAPI worker ~170 ms/request + `qa_learned_face_strip.png`) + `data_optics.py character` router entry.
- [x] Ran `scripts/calibration/run_calibration.py` across the full 34-case corpus (realistic + stylized, cross-checked against real `ChessMatch3` stylized busts) and locked empirically calibrated thresholds in `scripts/optics_thresholds.json` (`mesh_tier1` + `learned_optics.{realistic,stylized}`).
- [x] **Verify:** 34/34 automated accuracy across the calibration corpus (11/11 garments, 17/17 realistic characters, 6/6 stylized characters with single-family stylized misses routed to `WARN` -> Tier-3 Blind Critic).

### Milestone 4 — Tier-3 Blind Critic & Escalation Rules
- [x] Implemented `scripts/blind_critic.py` (sanitized neutral packet builder with metadata stripping, burned-in status header cropping, learned-strip verdict badge masking, leak scanner, strict JSON verdict schema `ingest`, optional `--backend fal`, and Upstream-vs-Downstream `route` gate + 44-check `--selftest`).
- [x] Updated `rules/visual-sanity-validation.md`, `rules/data-optics-planning.md`, `skills/ue-3d-asset-pipeline/SKILL.md`, `README.md`, and `PhysicsDirector/.agents/rules/visual-sanity-validation.md` with the blind-critic requirement and "Stop Polishing Garbage" escalation gate.
- [x] **Verify:** Zero-history blind critic subagents on 5 opaque neutral packets (`case_01`–`case_05`) rejected floating dress (`FIX_DOWNSTREAM`), independently caught underbust bra-cup form-fit on v3 (`FIX_DOWNSTREAM`), rejected deformed monster face (`REJECT_UPSTREAM_REROLL`, `conf 0.96`) and flat-mask PBR camouflage face (`REJECT_UPSTREAM_REROLL`, `conf 0.98`), and cleared clean facial anatomy on bald Lyra while flagging missing modular hair/lashes (`FIX_DOWNSTREAM`).

### Milestone 5 — Standalone `AgentDataOptics` UE 5.9 Plugin (`Solarian-Industries/AgentDataOptics`)
- [x] Scaffold `AgentDataOptics.uplugin` with `AgentDataOpticsCore` (pure C++, zero UHT, `ADO_NS` macro, feature-gated slices) and `AgentDataOpticsEditor` (thin `UAgentDataOpticsSubsystem` + USTRUCTs).
- [x] Implement core slices with Phase 2 two-sided clearance (`HoveringFloatingPixelCount`, `P50/P90/P95/MaxScreenSpaceClearanceMm`, boundary-rim 3D spatial-grid clearance, `RunGarmentFitDataOptics`, `RunClothSettleDeltaOptics`), Phase 3 Face ROI Glossy Matcap + 3D mirror symmetry + Face Laplacian roughness, all 5 roadmap slices (`ADO_LevelGrounding`, `ADO_LocomotionVat`, `ADO_LumenLookdev`, `ADO_UmgHud`, `ADO_NiagaraVfx`), and the optional UE-to-Python bridge (`RunExternalLearnedCharacterOptics`, `BuildBlindCriticPacket`, `RouteDataOpticsEscalation`).
- [x] Build `tools/vendor_ado.py`, `docs/vendoring-guide.md`, Fab-ready manifest/icon, and `AgentDataOpticsTests.cpp`.
- [x] **Verify:** Clean UE 5.9 Win64 `RunUAT BuildPlugin` + 7/7 `AgentDataOptics.*` automation tests passing under `-NullRHI`.

### Milestone 6 — Re-Vendor into `Solarian-Industries/PhysicsDirector` & Co-Existence Test
- [x] Renamed & migrated `BrianCLowe/PhysicsPainter` -> `Solarian-Industries/PhysicsDirector` (complete UE `[CoreRedirects]`, 3 plugin modules, host project, skills/docs).
- [x] Added `Plugins/PhysicsDirector/ado_vendor.json`, ran `python tools/vendor_ado.py --dest "Source/PhysicsDirectorEditor/Private/ThirdParty/AgentDataOptics" --namespace PhysicsDirectorADO --slices core,multicomp,garment,contour,groom,destructible,seam_diff,lod_pose_parity,nanite_optics,pose_integrity`, and wired `UPhysicsDirectorAgentSubsystem` to delegate `CaptureFullDetailShowcaseScreenshot`, `InspectGroomDataOptics`, `RunGarmentFitDataOptics`, `RunClothSettleDeltaOptics`, `RunModularSeamDifferentialOptics`, plus hover/3D-mirror-symmetry metrics on `RunActorMultiComponentDataOptics` & `RunContourAndSymmetryDataOptics` to `PhysicsDirectorADO::*` (`vendor_ado.py --check` green).
- [x] **Verify:** Test A (`PhysicsDirector` standalone, zero `AgentDataOptics` dep: 0 warnings/errors, 4/4 `PhysicsDirector.DataOptics.*` automation tests pass under `-NullRHI`) and Test B (`PhysicsDirector` + standalone `AgentDataOptics` enabled together in one UE 5.9 project: 0 UHT/symbol/linker collisions, 8/8 combined `AgentDataOptics+PhysicsDirector.DataOptics` automation tests pass in the same UE 5.9 process).

---

## 9. Key Technical Risks & Mitigations

| Risk | Mitigation |
| :--- | :--- |
| **UHT / linker collisions when vendoring into `PhysicsDirector`** | Enforce zero `USTRUCT`/`UCLASS`/`UENUM` in `AgentDataOpticsCore` and wrap all symbols in `ADO_NS` macro; test side-by-side compilation in Milestone 6. |
| **False positives on stylized/non-photoreal characters in `InsightFace`** | Pair `InsightFace` with `DINOv2` + `DSINE` normal-prior comparison, calibrate thresholds separately for `--style realistic` vs. `--style stylized` using the calibration corpus, and downgrade single-model misses to `WARN` that escalate to Tier-3 Blind Critic rather than blindly failing stylized art. |
| **False positives on intentionally loose garments (capes, bell sleeves, ballgowns)** | Never apply tight upper clearance bounds globally—enforce them *strictly* on gravity support zones (collar rim, shoulder tops, upper yoke) and support `--garment-style fitted | tunic | robe | cape` presets. |
| **Slow cold-start loading optional Tier-2 vision weights on every QA call** | Support an optional local persistent worker (`learned_optics.py --serve 127.0.0.1:8791`) so `data_optics.py character` finishes in `< 300 ms` once models are resident in memory/VRAM. |
| **UE 5.9 headless capture instability (VT/PSO/Substrate traps)** | Centralize all battle-tested UE 5.9 guards (`Editor.AsyncTextureCompilation=0`, `set_force_mip_levels_to_be_resident`, `get_statistics` sync compile, `RTF_RGBA32F`/`RTF_RGBA16F`, `PRM_USE_SHOW_ONLY_LIST`, Substrate diffuse-albedo metallic exception) inside `ADO_RhiGuards` so every lens inherits them automatically. |
