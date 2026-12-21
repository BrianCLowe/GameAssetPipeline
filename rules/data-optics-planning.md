---
trigger: always_on
description: Proactively offer building Data Optics (GPU render-data, VRAM buffer, and G-Buffer/AOV verification) support as part of suggested planning whenever a task involves rendered, deformed, simulated, shaded, textured, or visual outputs
---

# Proactive Data Optics in Suggested Planning

**Data Optics** is the practice of reading back actual GPU render data (post-compute VRAM vertex/tangent/strand buffers, float32 G-Buffers/AOVs such as `SCS_SceneDepth`, `SCS_Normal`, `SCS_BaseColor`, `SCS_SceneColorHDR`, multi-component pixel-owner deep Z-stacks, and uncamouflaged diagnostic heatmap strips) to verify what the GPU *actually* rendered mathematically, rather than relying solely on upstream CPU intent or subjective lit screenshots.

## When to Offer Data Optics Support

Whenever you encounter or plan a task whose output is **rendered, deformed, simulated, shaded, textured, fracturable, or laid out visually** — including:
- Physics & deformation solvers (Soft-Body, Chaos Cloth, Niagara Grooms, Sub-Skin Muscle / MLDeformer, Destructible fracture, Deformable denting)
- Procedural rigging, skinning, morph targets, modular character/outfit seams, or retargeting
- Materials, shaders, UE5 Substrate/Virtual Textures (`_VT`), lighting, or post-process passes
- 2D/3D asset generation, PBR map authoring, UV seams, or HUD/UI layout & contrast
- Visual bug hunts where artifacts can hide in dark fabric, shadows, grazing angles, or multi-frame motion

1. **Check Existing Coverage First:** Identify whether an existing Data Optics lens already measures the exact failure mode (e.g., `GameAssetPipeline` `data_optics.py` / `artcraft_qa_inspect.py` / `ue_gpu_asset_qa.py`, `learned_optics.py` / `data_optics.py character` (Tier-2 face/hand/pose), `blind_critic.py` (Tier-3), shared **`AgentDataOptics`** / **`PhysicsDirector`** methods `RunMeshDataOptics`, `RunMeshFourAngleDataOptics`, `RunAnimationDataOptics`, `RunActorMultiComponentDataOptics`, `RunContourAndSymmetryDataOptics`, `RunGarmentFitDataOptics`, `RunClothSettleDeltaOptics`, `RunModularSeamDifferentialOptics`, `InspectGroomDataOptics`, `RenderDataOpticsDiagnosticStrip`, standalone **`AgentDataOptics`** (`UAgentDataOpticsSubsystem`) methods `AuditMeshOrGarmentTopology`, `InspectDestructibleDataOptics`, `CompareMeshSurfaceDeformationOptics`, `CompareMeshToGeometryCacheOptics`, or **`PhysicsDirector`** (`UPhysicsDirectorAgentSubsystem`) methods `AuditGarmentTopology`, `InspectDomainDataOptics`).
2. **Proactively Offer Building Data Optics Support in Suggested Plans:** Whenever the task has a visual/rendered blind spot that existing lenses do not cover — or where a targeted new GPU buffer readback, AOV metric, or diagnostic heatmap strip would give sharper mathematical ground truth — **proactively propose building Data Optics support for it as an explicit option/step in your suggested plan**.
3. **Keep Proposals Concrete and Lightweight:**
   - Name the **specific blind spot** CPU logs or lit beauty screenshots could miss.
   - Specify the **exact GPU buffer / VRAM / AOV metric and visual strip overlay** that makes it deterministically measurable.
   - Pair Data Optics with **Two-Pass Common-Sense Visual Validation** (`visual-sanity-validation.md`): Data Optics provides deterministic numerical proof and uncamouflaged AOV heatmaps, while Two-Pass visual scanning catches unexpected holistic anomalies.
4. **Plan a Context-Isolated Final Verdict + Escalation Gate:** For characters, garments, and hero assets, plans must end with a Tier-3 blind critic run by someone other than the builder (`scripts/blind_critic.py` packet → fresh zero-history subagent or stateless API; the builder never self-certifies `SHIP`), then `blind_critic.py route` (exit `0` SHIP / `1` FIX_DOWNSTREAM / `3` REJECT_UPSTREAM_REROLL / `4` not final):

   | Failure Class | Plan Step |
   | :--- | :--- |
   | **Downstream bug** (`WORLD_GRID_FALLBACK*`, UV-seam normal flip, mip gutter `< 4 px`, `COLLIDER_CAPSULE_INFLATION_HOVER`, `GARMENT_*_FLOATING_GAP` with intact mesh, `BAKED_SHADOW_MUD*`) | Fix programmatically; re-run Gate 1/2 + fresh critic. |
   | **Upstream generative collapse** (`FACE_DETECTION_COLLAPSE`, `FACE_IDENTITY_DRIFT`, `HAND_ANATOMY_COLLAPSE`, face Laplacian + `FACE_NORMAL_RELIEF_CAMOUFLAGE`, critic `REJECT_UPSTREAM_REROLL`) — **dominates** | HARD STOP polishing; re-roll `tripo_mv` ↔ `hunyuan36_mv`, improve Stage-1/2 views, or MetaHuman head + garment-only. |
