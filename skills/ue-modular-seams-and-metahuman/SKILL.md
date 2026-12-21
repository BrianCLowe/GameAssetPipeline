---
name: ue-modular-seams-and-metahuman
description: >-
  Unreal Engine 5.6-5.9 runbook for diagnosing and eliminating mesh, animation,
  skinning, shading, and fracture seams across split modular characters (Body +
  Face + Outfits), BlendableBody & Fab MetaHumans, procedural bone/weight
  injection, Marvelous Designer sewing panels, and glTF Chaos Destructible
  RootProxy props. Activate whenever a character, outfit, MetaHuman, or
  destructible mesh shows a collarbone/neck/hip crack, 1-pixel border line, or
  asymmetric live-PIE deformation.
---

# UE 5.6–5.9 Modular Character, MetaHuman & Asset Seam Runbook

Use this skill whenever assembling or debugging **split-component modular characters** (`Body` + `Face` + `LeaderPose` outfits), **UE 5.6–5.9 `BlendableBody` / Fab MetaHumans**, **procedural bone & skin-weight tooling**, **Marvelous Designer panel garments**, or **Chaos Destructible glTF props** showing visible seams, gaps, or 1-pixel dark border lines.

---

## 1. Triage First: Live PIE Motion vs. Static Frame-0 Captures

- **Never Trust a Static `Editor`-World `SceneCapture2D` Alone**:
  - In `EWorldType::Editor`, `USkeletalMeshComponent` (`SkeletalMeshComponent.cpp:3362`) flips `SpaceBaseBuffers` **synchronously on the Game Thread** and disables Screen-Space `ShowFlags.SubsurfaceScattering` by default on `SceneCapture2D` — masking 1-frame async PIE pose-copy lag, active RBF/muscle flexion shear, and SSS profile mismatches!
  - Always verify across **real consecutive engine frames** (`unreal.register_slate_post_tick_callback` with `set_update_animation_in_editor(True)` on both `Body` and `Face`, or live PIE) at full stride/arm-swing extremes.
- **Automated GPU Differential Diagnosis & Stock-UE-5.9 Native Fix (`AgentDataOptics` + `PhysicsDirector`)**:
  - Run **`run_modular_seam_differential_optics(body_comp, face_comp, 384, seam_png, True)`** (`UAgentDataOpticsSubsystem` or `UPhysicsDirectorAgentSubsystem`) to audit paired 3D open-boundary VRAM across **`LOD0..LOD3`** (syncing `ULODSyncComponent` and warming GPU SkinCache per LOD) AND toggle `ContactShadows`, `SubsurfaceScattering`, and `Specular` ON vs. OFF on linear `SCS_SceneColorHDR` across 4 zoomed seam cameras (`FrontCollar`, `SideNeck`, `OverheadTrap`, `BackNeck`), outputting exact `SEAM_*` cause codes + a 4-panel color-coded Seam Attribution PNG strip.
  - **Empirical Stock UE 5.9 MetaHuman Findings (Proven on Live RTX 4090 D3D12 against `BP_TinaAssembled`):**
    1. **Multi-LOD Split-Normal Explosion (`7.41° → 20.50° → 31.13° → 45.37°`):** UE's SkeletalMesh builder & LOD reducer compute open-boundary normals independently per mesh without seeing mating triangles on the opposite half, causing a shading crease that gets monotonically worse at LOD1–LOD3.
    2. **Baked `~1.49 mm` Front-Sternum Crack (`233` background crack pixels):** Present even in raw bind pose with zero PostProcessAnimBP.
    3. **Screen-Space Contact Shadow Crease (`CS = 0.050`):** `bCastContactShadow = true` defaults on both components.
    4. **Opposite-U UV Layout (`~178°` TangentX delta):** MetaHuman Body & Face UV islands run opposite U directions along the collarbone, already compensated by their baked normal maps — never flag tangent-frame twist alone unless WorldNormal AOVs step across the seam. Also note `Face` material slot `0` is `MI_Teeth_Baked` (`SSP_teeth_unified`), while skin lives on higher slots (`MI_Face_Skin_Baked_*` -> `SSP_skin_unified`).
    5. **MetaHuman `LOD2`/`LOD3` Baked Compensation Normal Map (`T_BakedNormal_LOD3`):** At `LOD2` and `LOD3`, `Face` switches to `MI_Face_Skin_Baked_LOD3_VT` (`Normal LOD Baked = T_BakedNormal_LOD3`), which was baked against `Face`'s authored coarse LOD2/LOD3 vertex normals, whereas `Body` stays on `MI_Body_Baked_VT` (`T_Body_N_VT`, baked for smooth `LOD0` normals) across all LODs. Overwriting `Face` LOD2/LOD3 vertex normals double-compensates `T_BakedNormal_LOD3` (`~17°` shoulder step); instead, project `LOD0`'s smooth unified normal onto `Body` LOD1–LOD3 while preserving `Face`'s authored vertex normals on any LOD whose skin material carries `Normal LOD Baked` (drops `LOD2` pixel normal step `18.7° → 4.6°` / `3.9°` mid-animation, `LOD3` `31.3° → 7.9°`).
    6. **Blueprint `set_editor_property` & `ULODSyncComponent` Traps:** Never call `comp.set_editor_property(...)` on components of a spawned Blueprint MetaHuman inside Python diagnostic loops (UE 5.9 runs `AActor::RerunConstructionScripts()`, destroying/renaming components to `TRASH_SkeletalMeshComponent_*`), and always sync any owning `ULODSyncComponent->ForcedLOD` + `UpdateLODStatus()` + `RecreateRenderState_Concurrent()` + GPU warmup when auditing explicit `SetForcedLOD()` levels (automated inside `RunModularSeamDifferentialOptics`).
  - **One-Call Native Stock-UE-5.9 Fix (`auto_fix_modular_character_seams`):** `UAgentDataOpticsSubsystem::AutoFixModularCharacterSeams(body_comp, face_comp, ...)` (also exposed on `UPhysicsDirectorAgentSubsystem::AutoFixModularCharacterSeams`) welds Body seam vertices onto Face across `LOD0..LOD3` (preserving Face RigLogic DNA) with smooth `2.5 cm` interior feathering, unifies smooth normals across `LOD0` and projects them onto `Body` LOD1–LOD3 (preserving `Face` LOD2/LOD3 tangent frames whenever `Normal LOD Baked` is present), locks `BuildSettings.bRecomputeNormals = false` & `bRecomputeTangents = false`, copies Face seam skin weights onto Body by bone name, disables `bCastContactShadow` and URO, wires `Face->SetTickGroup(TG_PostPhysics)` + `AddTickPrerequisiteComponent(Body)`, and unifies skin `SubsurfaceProfile` (`1.49 mm -> 0.0003 mm` / `0` cracks across `LOD0..LOD3` and active `mhc_body_rom_body` animation extremes).
- **3-Check Seam Isolation**:
  1. **Shared Bone Delta**: Compare world-space transforms of all shared bones (`spine_04`, `spine_05`, `clavicle_l/r`, `clavicle_pec_l/r`, `neck_01/02`, `head`) between `Body` and `Face`. Anything `> 0.0001 cm` points to **pose-copy lag, `SetLeaderPoseComponent`, or legacy neck correctives** (§2).
  2. **Body-Only Bone Shear**: If shared bones match to `0.0000 cm` at rest yet a crescent crack opens only during arm/leg swings, a **body-only procedural/physics bone** (`pp_*`, muscle, jiggle) is weighting vertices inside the open seam collar (§4).
  3. **G-Buffer / Shading Seam**: If geometry is `0.0000 cm` watertight across all frames yet a `1 px` dark line or brightness step traces the border, check **screen-space contact shadows, `SubsurfaceProfile`, and imported normals** (§3).

---

## 2. MetaHuman `BlendableBody` Collarbone & Neck Seam (`[UE 5.6–5.9]`)

When assembling a MetaHuman on a custom C++ `AActor` / `ACharacter` without `BP_<Name>Assembled`:

1. **Never Call `FaceMesh->SetLeaderPoseComponent(BodyMesh)`**:
   - MetaHuman `FaceMesh` uses `Face_Archetype_Skeleton` (with 55+ `FACIAL_*` neck/jaw bones) and requires `/MetaHumanCharacter/Face/ABP_Face` (`FAnimNode_CopyPoseFromMesh` with `bUseAttachedParent = true`) attached to a parent component literally named **`"Body"`** (with the face named **`"Face"`** to match `UMetaHumanComponentUE`). `SetLeaderPoseComponent` silently disables `ABP_Face_PostProcess`.
2. **Disable Legacy Bridge Neck Correctives on `FaceMesh->GetPostProcessInstance()`**:
   - **Trap**: `/MetaHumanCharacter/Face/ABP_Face_PostProcess` defaults `"Enable Neck Correctives" = true` and `"Enable Neck Procedural Control Rig" = true` (legacy UE 5.0–5.5 fixed-archetype offsets). On UE 5.6–5.9 `BlendableBody` MetaHumans (`EMetaHumanBodyType::BlendableBody == 0`), collarbone vertices are *already* welded 1:1 — leaving those flags `true` actively pries open a `1–2 mm` collarbone gap!
   - *(Note)*: Even `UMetaHumanComponentUE` only calls `PostInitAnimBP(Face)` inside `BeginPlay()` (`MetaHumanComponentUE.cpp:28-31`), leaving seams open in Editor previews unless configured in `OnConstruction` too.
   - Set on `FaceMesh->GetPostProcessInstance()`, `FaceMesh->GetAnimInstance()`, and `AsConst(*FaceMesh).GetLinkedAnimInstances()` *(in UE 5.9 the non-const `GetLinkedAnimInstances()` overload is `private:`)*:
     - `"BodyTypeIndex"` = `0`
     - `"Rig Logic LOD Threshold"` = `-1` (`INDEX_NONE`)
     - `"Enable Neck Correctives"` = `false`
     - `"Enable Neck Procedural Control Rig"` = `false`
3. **Fix Live 60+ FPS PIE 1-Frame Async Pose-Copy Lag (`TG_PostPhysics`)**:
   - **Root Cause**: When both `BodyMesh` and `FaceMesh` tick in `TG_PrePhysics` under async `ParallelAnimationEvaluation`, `AddTickPrerequisiteComponent(BodyMesh)` only orders `TickComponent` kickoff — `FAnimNode_CopyPoseFromMesh::PreUpdate()` (`AnimNode_CopyPoseFromMesh.cpp:164`) snapshots `BodyMesh->GetComponentSpaceTransforms()` on the Game Thread *before* `BodyMesh`'s `FParallelAnimationCompletionTask` flips buffers, leaving `FaceMesh` **1 frame behind `BodyMesh`** during fast vertical run bounce!
   - **Fix**:
     ```cpp
     BodyMesh->PrimaryComponentTick.TickGroup = TG_PrePhysics;
     BodyMesh->bEnableUpdateRateOptimizations = false;

     FaceMesh->PrimaryComponentTick.TickGroup = TG_PostPhysics;
     FaceMesh->bEnableUpdateRateOptimizations = false;
     FaceMesh->AddTickPrerequisiteComponent(BodyMesh);
     ```
4. **Lock Matched LODs & Check Unpacked Fab LOD Offsets**:
   - Lock `SetForcedLOD(1)` (or drive all parts via `ULODSyncComponent`) across `Body`, `Face`, and conformed `LeaderPose` outfits so seam vertex topology never diverges across LOD screen-size thresholds.
   - **Unpacked Fab MetaHuman Quirk**: Check `FaceMesh` material slot names — some Fab listings export `FaceMesh` starting at MetaHuman Head LOD1 (`head_LOD1_shader_shader`, ~`19k` verts, omitting `head_shader_shader` LOD0) while `BodyMesh` exports at Body LOD0 (`~32k` verts). Never allow `FaceMesh` to drop to LOD1+ while `BodyMesh` stays at LOD0.

---

## 3. Screen-Space Rendering Seams (`0.0000 cm` Gap Yet Visible `1 px` Line)

1. **Screen-Space Contact Shadows (`bCastContactShadow = false`)**:
   - **Symptom**: A razor-thin `1 px` dark pencil line traces the upper-chest / collarbone arc in lit viewports and PIE even when `Body` and `Face` vertices match to `0.0000 cm` (reproduces on factory `BP_<MetaHuman>Assembled` too).
   - **Root Cause**: `UDirectionalLightComponent::ContactShadowLength > 0` marches screen-space G-buffer depth rays; where separate `Face` and `Body` draw calls meet along an open edge, `1-ULP` depth variance triggers a false 1-pixel contact-shadow edge.
   - **Fix**: Set `bCastContactShadow = false` on split modular `Body`, `Face`, and `Outfit` `USkeletalMeshComponent`s (or `ContactShadowLength = 0.0f` on directional lights, relying on Virtual Shadow Maps / Hardware Ray-Traced Shadows).
2. **Unified `SubsurfaceProfile` (`SSP_skin_unified`)**:
   - **Symptom**: Noticeable skin shading / brightness step across the collarbone border in live PIE (`ShowFlags.SubsurfaceScattering` enabled).
   - **Root Cause**: Unpacked Fab MetaHuman `MaterialInstanceConstant`s (`MI_Body_Baked_VT`, `MI_Face_Skin_Baked_*_VT`) frequently lose their `SubsurfaceProfile` reference (`None`).
   - **Fix**: Enable `bOverrideSubsurfaceProfile = true` and assign `/MetaHumanCharacter/Lookdev_UHM/Skin/Materials/SSP_skin_unified` across **all** `Body` and `Face` LOD skin material instances, and set `bTransmission = true` on key/fill directional lights.
3. **Lookdev Key-Light Penumbra on Smooth Stylized Skin**:
   - Avoid `>45°` sideways raking key lights with default `0.53°` hard sun disks on stylized characters lacking high-frequency skin pores/landmarks — hard grazing shadows exaggerate contour curvature and create optical illusions of L/R asymmetry. Use `~30–35°` off-axis key angles, `LightSourceAngle = 3.0–4.0°` (`LightSourceSoftAngle = 1.8–2.5°`), and a `~2.3:1` key-to-fill ratio.

---

## 4. Procedural Skinning, Bone Injection & Modular Outfit Seams

1. **Preserve Imported Vertex Normals & Tangents**:
   - Before calling `CommitMeshDescription` on a modified `USkeletalMesh`, verify valid imported normals exist and lock `LODInfo->BuildSettings.bRecomputeNormals = false` and `bRecomputeTangents = false`. Recomputing normals on split body meshes diverges boundary normals away from the separate head/limb mesh.
2. **4-Ring + `1.6 cm` 3D Open-Boundary Collar & Stale-Weight Scrubbing**:
   - Position-weld `0.25 mm` coincident UV/panel vertices first so *only* true exterior open boundaries (`WeldedEdgeTriCount == 1`: neck/collarbone, wrists, ankles) are detected.
   - On high-density (`>= 2,048` vert) meshes (`32k`-vert MetaHumans have `< 2 mm` triangle rings!), lock **4 topological rings PLUS a `1.6 cm` 3D Euclidean band** around open boundaries to `0.0` procedural weight, write *only* modified `FVertexID`s (never run global `NormalizeAllWeights()` across untouched seam vertices), and actively scrub/restore any stale procedural weights inside that protected collar on re-bake.
3. **Never Steal Weights Across Bending Joints or Parent to MetaHuman RBF Helpers**:
   - Carve procedural child-bone skin weights strictly from the parent bone's own rigid anatomical segment (never steal across `pelvis <-> thigh` or `spine <-> clavicle/upperarm`, which tears horizontal hip/collarbone shelves during limb swings).
   - **Exclude RBF / Twist Helper Bones**: Never parent procedural chest, pectoral, or glute bones to lateral MetaHuman RBF corrective helpers (`spine_04_latissimus_l/r`, `clavicle_pec_l/r`, `upperarm_fwd_l/r`, `thigh_in_l/r`). `ABP_Body_PostProcess` rotates `spine_04_latissimus_l/r` on arm swing, swinging child chest bones ~`5 cm` inward across a lever arm and indenting the lower ribcage! Parent strictly to midline `spine_04` / `pelvis` and set `EBoneTranslationRetargetingMode::Skeleton` on `USkeleton`.
   - **Never Reorder `0..N-1` `USkeleton` Bones**: Never call `USkeleton::MergeAllBonesToBoneTree` with `a.Skeleton.AllowIncompatibleSkeletalMeshMerge=1` on custom MetaHumans (scrambles compressed `UAnimSequence` track indices); append new leaf bones strictly at the tail and explicitly call `Skeleton->MarkPackageDirty()` + save the `USkeleton` package in headless Python.
4. **Weld `0.2 mm` Marvelous Designer / CLO3D Sewing-Panel Seams**:
   - Exported garments split UV sewing panels into unwelded coincident vertices (`<= 0.2 mm` apart). Position-weld `0.2 mm` equivalence classes before topological skin-weight transfer or Chaos Cloth `MaxDistance` smoothing so panel borders move identically and never split open under motion.

---

## 5. glTF / StaticMesh Chaos Destructible UV-Seam Cracks (`[UE 5.7–5.9]`)

- **Symptom**: An unbroken `UGeometryCollection` with `RootProxyData` displays hairline sky-colored cracks along UV island borders (face, collar, hat trim) before any fracture occurs.
- **Root Cause**: glTF/GLB imports split vertices along UV seams (`VertexInstances >> Vertices`). When Nanite is enabled on that `UStaticMesh`, UE 5.9's `UGeometryCollectionRootProxyRenderer` renders the coarse **Nanite fallback mesh** rather than full Nanite clusters, pulling unwelded UV borders apart.
- **Fix**: Disable Nanite on UV-split `UStaticMesh` assets (`StaticMeshEditorSubsystem.set_nanite_settings` → `enabled = False`) *before* generating the Voronoi `UGeometryCollection`.
