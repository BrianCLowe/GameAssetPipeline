# GameAssetPipeline

Reusable 3D art, PBR polish, **Data Optics** (deterministic multi-buffer & pixel metrology for AI agents), game SFX mastering, and Unreal Engine 5.9 production skills & scripts — forged in production and structured to drop into any game project.

## Contents

```text
GameAssetPipeline/
├── README.md
├── .env.example                          # API key & env override template (FAL_KEY, ELEVENLABS_API_KEY for external API/MCP, tool/UE paths)
├── docs/
│   ├── status-and-next-steps.md          # Decisions and why, lessons, and what is open
│   └── agent-data-optics-plan.md         # 3-repo Agent Data Optics architecture, calibration & implementation plan
├── skills/
│   ├── ue-3d-asset-pipeline/SKILL.md          # Multi-view turnarounds, fal.ai/ComfyUI 3D, Blender 5.3, UE 5.9 import & Data Optics
│   ├── artcraft-data-optics/SKILL.md          # Data Optics for MaterialCraft, TextureCraft, VectorCraft, 2D I2I Edit-Drift & Turnarounds
│   ├── ue-modular-seams-and-metahuman/SKILL.md # UE 5.6-5.9 modular character, MetaHuman BlendableBody, outfit & glTF seam runbook
│   └── game-sfx-pipeline/SKILL.md             # ElevenLabs v3 PCM, atomic prompts, RMS mastering & listening QA
├── scripts/
│   ├── data_optics.py                    # Unified Data Optics CLI router across all 9 2D, UI, ArtCraft, Blender 3D, UE 5.9 GPU & Tier-2 lenses
│   ├── run_flux3_character.py            # Local RTX 4090 FLUX.3 Klein 2K Front & 1-page turnaround generator
│   ├── run_tatami_pbr.py                 # Local RTX 4090 Comfy Tatami seamless PBR generator + Data Optics + MaterialCraft handoff
│   ├── slice_turnaround_upscale.py       # Stage 3 cyclorama turnaround slicer, 4x-UltraSharp upscaler & baseline QA
│   ├── run_fal_3d.py                     # Paid fal.ai 3D runner (Tripo H3.1 by default), with a spending limit and --resume
│   ├── make_prop.py                      # One command: picture, Tripo, prep, Gate 1, Unreal import, Gate 2
│   ├── ue_import_prop.py                 # Imports a prepared GLB into UE 5.9 and checks its textures
│   ├── prep_prop.py                      # Blender: weld, decimate, re-bake and level a prop without tearing or smearing it
│   ├── blender_launch.py                 # Runs a script inside headless Blender when started from ordinary Python
│   ├── mesh_qa_inspect.py                # Data Optics (`mesh` / Gate 1): Blender 5.3 topology, PBR mud, AOVs & 2D Ref IoU/Z-calipers
│   ├── surface_optics.py                 # Gate 1 ripple in reflections, inward parts, unpainted texture & real glow/glass/moving parts
│   ├── reference_pose.py                 # Gate 1 camera finder for top and three-quarter reference pictures
│   ├── garment_fit_optics.py             # Tier-1 two-sided garment clearance, collar rim gap & cutaway strip module
│   ├── character_roi_optics.py           # Tier-1 Face/Hand/Collar ROI auto-zoom, glossy matcap & 3D mirror symmetry
│   ├── optics_draw.py                    # Shared PNG/heatmap/annotation drawing helpers
│   ├── optics_thresholds.json            # Empirically calibrated Tier-1/Tier-2 WARN/FAIL thresholds
│   ├── ue_gpu_asset_qa.py                # Data Optics (`ue_gpu` / Gate 2): UE 5.9 D3D12 float32 G-Buffer, pinhole, HDR & GPU motion
│   ├── ue_export_metahuman_ref.py        # UE 5.9 headless MetaHuman CombinedSkelMesh + bone landmark exporter
│   ├── prep_metahuman_garment.py         # Blender 5.3 open-shell garment prep, 5-slice arm fit, PBR bake & MetaHuman weights
│   ├── ue_package_metahuman_outfit.py    # UE 5.9 Option B packager (UChaosClothAsset + UChaosOutfitAsset + WardrobeItem)
│   ├── ue_verify_metahuman_outfit.py     # UE 5.9 multi-build ResizeOutfitTemplate + PhysicsDirector Gate 2 D3D12 verifier
│   ├── artcraft_qa_inspect.py            # Data Optics (`material`/`texture`/`vector`/`ui`/`edit_drift`/`turnaround`)
│   ├── learned_optics.py                 # Optional Tier-2 learned optics (`character` lens): face/identity/DINOv2/multi-view DSINE/eye-gaze/hands/full-body pose
│   ├── setup_learned_optics.ps1          # Reproducible GPU/CPU `.venv-optics` & model cache setup script for Tier-2 learned optics
│   ├── blind_critic.py                   # Tier-3 context-isolated blind critic packet + verdict schema + "Stop Polishing Garbage" router
│   ├── code_props/                       # Props built by script: medieval door, long hair, baroque muscle car (also rebuilt on a Tripo shape)
│   ├── sfx_qa_master.py                  # Role-based active-RMS mastering, onset trim & de-harshing
│   ├── run_blender.ps1                   # Blender 5.3 OptiX launcher (keeps optix7cache.db out of repo root)
│   └── calibration/                      # Calibration corpus manifest, synthetic defect generators & `run_calibration.py`
└── rules/
    ├── ultrawide-hud-centering.md        # 32:9 Dual-4K centered 16:9 HUD/UI safe-zone rule
    ├── data-optics-planning.md           # Proactive Data Optics planning + Upstream-vs-Downstream escalation gate
    ├── plugin-agent-discoverability.md   # Source-less MCP/Python plugin & tool discoverability standard
    └── visual-sanity-validation.md       # Two-Pass ("What Shouldn't Be There?" Clay + 4-Angle first) + blind-critic rule
```

## API Keys & `.env` Setup (Zero Duplication Across Projects)

Never commit `.env` (already in `.gitignore`). Only `scripts/run_fal_3d.py` and `scripts/blind_critic.py` read `.env` / `.env.local` directly (for `FAL_KEY`, checking in order below so `.env` files act as fallbacks when OS/User env is unset rather than overriding User env). All other scripts read OS/process environment variables directly, and `ELEVENLABS_API_KEY` is for external ElevenLabs API/MCP calls (`game-sfx-pipeline` skill):
1. **Windows User / Process Environment Variables** *(Recommended — set once, takes precedence in every project automatically!)*:
   ```powershell
   [Environment]::SetEnvironmentVariable("FAL_KEY", "<your_fal_key>", "User")
   [Environment]::SetEnvironmentVariable("ELEVENLABS_API_KEY", "<your_elevenlabs_key>", "User")
   ```
2. **Current project's `.env.local` / `.env`** *(per-project fallback when OS/User env is unset)*
3. **`GameAssetPipeline/.env.local` / `GameAssetPipeline/.env`** *(central fallback when neither OS/User nor project `.env` sets the key)*

## Using These Skills in Any Project

### Option A — Global Install (Recommended: Available in Every Project Automatically)
Copy or symlink the skills into `$HOME\.agents\skills\` (or `~/.agents/skills/`):
```powershell
Copy-Item -Recurse ".\skills\*" "$HOME\.agents\skills\" -Force
```

### Option B — Per-Project Install
Copy into `<YourGame>\.agents\skills\` and `<YourGame>\.agents\rules\`:
```powershell
Copy-Item -Recurse ".\skills\*" "<YourGame>\.agents\skills\" -Force
Copy-Item ".\rules\*" "<YourGame>\.agents\rules\" -Force
```

## Quick Reference — Verified fal.ai 3D Costs

| Flag | Model | Est. Cost | Notes |
| :--- | :--- | :---: | :--- |
| `tripo` | Tripo H3.1 (single view) | `$0.60` | Great for symmetric props & ornaments |
| `tripo_mv` | Tripo H3.1 Multiview | `$0.60` | **Default hero pick** for creatures/characters (`front,left,back`) |
| `hunyuan` | Hunyuan 3D v3.1 Pro | `$0.525` | Fast single-view PBR |
| `hunyuan36` | Hunyuan 3D v3.6 | `$1.40` | High-detail 4K PBR single-view |
| `hunyuan36_mv` | Hunyuan 3D v3.6 Multiview | `$2.00` | High-detail 4K PBR multiview |
| `rodin` | Hyper3D Rodin v2.5 | `$0.40` | Budget delighted PBR |
| `meshy` | Meshy 7.1 | `$1.20` | 4K geometry comparison |

## Data Optics — Unified 9-Lens Deterministic Agent Verification (`scripts/data_optics.py`)

Vision models squint at single PNG screenshots and rationalize away subtle seams, baked lighting mud, `I2I` pose drift, unreadable `14 pt` HUD labels, or UE5 fallback shaders. **Data Optics** pairs uncamouflaged multi-angle/multi-buffer contact sheets with deterministic floating-point metrology across 9 lenses (plus Tier-3 blind-critic routing):

| Lens (`data_optics.py <lens>`) | Target Stage | Key Failure Modes Caught |
| :--- | :--- | :--- |
| **`edit_drift`** | 2D `I2I` (`FLUX.3` / `PhotoCraft`) | Telephone-game pose/scale drift (`IoU`), cyclorama tint shift, collateral `CIE L*a*b*` mutation outside target region |
| **`turnaround`** | Pre-3D Multiview (`01_front..03_back`) | Crown/sole baseline mismatch, flipped asymmetric props/hats (`Front` vs `Mirrored-Back` `IoU`), vertical belt/hem drift, left and right views of different objects, floor reflections left in the cut-out |
| **`material`** | `MaterialCraft` PBR exports | `3x3` periodic tile-wrap cliffs, Lumen coal/snow albedo traps, dead/crushed height & roughness channels |
| **`texture`** | `TextureCraft` 3D bakes & masks | `< 4 px` UV mip-bleed gutters, unfolded Darboux 3D UV-seam normal jumps (`+Y` vs `-Y`), dead `0%` / flooded `>88%` masks |
| **`vector`** | `VectorCraft` UI / map icons | Artboard edge clipping, Dark-HUD & Light-Parchment WCAG contrast, `64/32/24 px` fuzz & counter-hole collapse |
| **`ui`** | Game HUD, Menus, `9-Slice` & Buttons | `32:9` outer-wing safe-zone leaks, snow/dungeon/clutter translucency legibility, `1:1` anti-blur text crops, `9-slice` stretch smear & hover jitter |
| **`mesh`** *(Gate 1)* | Blender 5.3 3D + 2D Ref Match | Floating trash, webbed thighs, baked-AO albedo mud, rippled reflections, parts facing inwards, unpainted texture, missing glow/glass/moving parts (`--expect`), Raw Clay/Normal/Stripe AOVs, and `--ref-front/side/back/top` + `--ref-front-three-quarter` / `--ref-rear-three-quarter` `IoU` + `Z`-calipers |
| **`ue_gpu`** *(Gate 2)* | UE 5.9 D3D12 Headless / MCP | `WorldGridMaterial` / `DefaultTexture` checkerboards, float32 depth pinholes/cracks, HDR clipping, frozen VAT/anim or skinning spikes |
| **`character`** *(Tier 2, optional)* | `learned_optics.py` face/hand/body ROI vs. 2D concept | Deformed/monstrous faces (`FACE_DETECTION_COLLAPSE`), eye/mouth appeal asymmetry, identity drift vs. `01_front.png`, frontal & `l35`/`r35`/`p90` billboard normal camouflage (`FACE_MULTIVIEW_NORMAL_COLLAPSE`), fused hands, full-body limb collapse (`BODY_POSE_ANATOMY_COLLAPSE`) |
| **`blind_critic.py`** *(Tier 3)* | Final verdict by a zero-history critic | Builder confirmation bias; routes `SHIP` / `FIX_DOWNSTREAM` / `REJECT_UPSTREAM_REROLL` / `ESCALATE_BLIND_CRITIC` (with deterministic `--state-file` max-2-iteration hard stop) |

```powershell
# Picture to checked model in Unreal in one command. Shows the cost and stops until you add --pay:
python scripts\make_prop.py --name barrel --images front.png left.png back.png --height-m 0.9 --uproject "<Game>.uproject"
# The same from a model you already have (free):
python scripts\make_prop.py --name barrel --glb raw.glb --height-m 0.9 --uproject "<Game>.uproject"
# On a shared PC, add --queue <path>\ueq.py so Blender and Unreal wait their turn. Add --faces=-X if Gate 1's FRONT picture shows another side.

# Game-ready version of a generated model, without tearing its UV seams:
python scripts\prep_prop.py --input output\fal_3d\barrel\tripo\barrel_tripo.glb --out output\sm_barrel.glb --target-tris 65000 --height-m 0.9

# Dry-run fal.ai cost check (zero spend):
python scripts\run_fal_3d.py --images front.jpg left.jpg back.jpg --slug hero_prop --models tripo_mv --dry-run

# 2D I2I Edit-Drift & Pre-3D Turnaround Optics:
python scripts\data_optics.py edit_drift --before living.png --after wounded.png --max-mutated-pct 35 --strict
python scripts\data_optics.py turnaround --front 01_front.png --side 02_left.png --back 03_back.png --right 04_right.png --strict

# ArtCraft 2D/3D/Vector Optics & Local Comfy Tatami PBR:
python scripts\run_tatami_pbr.py --slug castle_stone --size 2048 --auto-start-comfy --pack-orm --prompt "Seamless tileable texture, flat top-down orthographic view of weathered medieval castle ashlar limestone..."
python scripts\data_optics.py material --dir output\mat_export --out-dir output\optics_mat --strict
python scripts\data_optics.py texture --dir output\tex_export --mesh hero.glb --out-dir output\optics_tex --strict
python scripts\data_optics.py vector --input output\map_pin.png --out-dir output\optics_vec --strict
python scripts\data_optics.py ui --input output\hud_32x9.png --out-dir output\optics_hud --strict
python scripts\data_optics.py ui --input output\dialog_frame.png --nine-slice 48,48,48,48 --hover output\dialog_hover.png --strict

# 3D Gate 1 (Blender 5.3 + 2D Reference IoU/Z-Calipers) & Gate 2 (UE 5.9 D3D12 G-Buffer & Motion):
python scripts\data_optics.py mesh --input polished_hero.glb --ref-front 01_front.png --ref-side 02_left.png --out-dir output\qa_hero --strict
python scripts\data_optics.py ue_gpu --uproject "<Game>.uproject" --asset "/Game/Chars/SK_Hero" --anim "/Game/Anims/AS_Walk" --out-dir output\ue_qa_hero --strict

# Tier-3 blind critic (packet for a fresh zero-history subagent) + escalation routing (exit 0/1/3, 4 = not final):
python scripts\blind_critic.py --brief "<art brief>" --ref-image 01_front.png --strip qa_learned_face_strip.png --strip qa_garment_fit_optics_strip.png --out-dir <neutral_dir>
python scripts\blind_critic.py ingest --packet <neutral_dir>\blind_critic_packet --verdict critic_reply.json
python scripts\blind_critic.py route --mesh-report mesh_qa_report.json --learned-report learned_optics_report.json --verdict <neutral_dir>\blind_critic_verdict.json
```

## Optional Companion MCP Suite (ArtCraft + Data Optics)

If you use the open-source **ArtCraft** desktop suite (`VectorCraft`, `MaterialCraft`, `TextureCraft`, `PhotoCraft`), each app ships a headless `*-cli` binary with a built-in `mcp` stdio server. Pair them with `skills/artcraft-data-optics/SKILL.md` (`scripts/data_optics.py`) for deterministic post-cook verification across procedural tileable PBR (`MaterialCraft`), 3D active-UV & seam-normal baking (`TextureCraft`), multi-scale HUD/minimap icons (`VectorCraft`), and layered/diffusion edits (`PhotoCraft` / `FLUX.3`).
