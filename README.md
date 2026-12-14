# GameAssetPipeline

Reusable 3D art, PBR polish, game SFX mastering, and Unreal Engine 5.9 production skills & scripts — forged in production on **Chess Cascade** and structured to drop into any game project.

## Contents

```text
GameAssetPipeline/
├── README.md
├── .env.example                          # API key template (FAL_KEY, ELEVENLABS_API_KEY)
├── skills/
│   ├── ue-3d-asset-pipeline/SKILL.md          # Multi-view turnarounds, fal.ai/ComfyUI 3D, Blender 5.3, UE 5.9 import
│   ├── artcraft-data-optics/SKILL.md          # Post-cook numerical metrology for MaterialCraft, TextureCraft & VectorCraft
│   ├── ue-modular-seams-and-metahuman/SKILL.md # UE 5.6-5.9 modular character, MetaHuman BlendableBody, outfit & glTF seam runbook
│   └── game-sfx-pipeline/SKILL.md             # ElevenLabs v3 PCM, atomic prompts, RMS mastering & listening QA
├── scripts/
│   ├── run_flux3_character.py            # Local RTX 4090 FLUX.3 Klein 2K Front & 1-page turnaround generator
│   ├── slice_turnaround_upscale.py       # Stage 3 cyclorama turnaround slicer, 4x-UltraSharp upscaler & baseline QA
│   ├── run_fal_3d.py                     # Paid fal.ai 3D runner (Tripo H3.1 MV, Hunyuan 3.6 MV, Rodin, Meshy)
│   ├── mesh_qa_inspect.py                # Gate 1: Headless Blender 5.3 topology Z-slices, PBR mud QA & Clay/Normal/PBR AOV sheet
│   ├── ue_gpu_asset_qa.py                # Gate 2: Zero-compile UE 5.9 float32 G-Buffer, pinhole, HDR & GPU motion validator
│   ├── artcraft_qa_inspect.py            # ArtCraft Data Optics: seamless tile-wrap, 3D UV-seam normal & 24px HUD icon QA
│   ├── sfx_qa_master.py                  # Role-based active-RMS mastering, onset trim & de-harshing
│   └── run_blender.ps1                   # Blender 5.3 OptiX launcher (keeps optix7cache.db out of repo root)
└── rules/
    ├── ultrawide-hud-centering.md        # 32:9 Dual-4K centered 16:9 HUD/UI safe-zone rule
    └── visual-sanity-validation.md       # Two-Pass ("What Shouldn't Be There?" Clay + Multi-Angle first) visual QA rule
```

## API Keys & `.env` Setup (Zero Duplication Across Projects)

Never commit `.env` (already in `.gitignore`). Scripts look for keys in this order:
1. **Windows User Environment Variables** *(Recommended — set once, works in every project automatically!)*:
   ```powershell
   [Environment]::SetEnvironmentVariable("FAL_KEY", "<your_fal_key>", "User")
   [Environment]::SetEnvironmentVariable("ELEVENLABS_API_KEY", "<your_elevenlabs_key>", "User")
   ```
2. **Current project's `.env` / `.env.local`** *(per-project override)*
3. **`GameAssetPipeline/.env`** *(central fallback if you prefer a single gitignored file here)*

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

```powershell
# Dry-run cost check (zero spend):
python scripts\run_fal_3d.py --image front.jpg --left left.jpg --back back.jpg --slug hero_prop --models tripo_mv --dry-run

# Gate 1 — Pre-UE headless Blender 5.3 topology, PBR mud & 3-row Clay/Normal/PBR AOV audit:
python scripts\mesh_qa_inspect.py --input polished_hero.glb --mode auto --out-dir output\qa_hero --strict

# Gate 2 — Post-import headless UE 5.9 D3D12 G-Buffer, pinhole & animated GPU motion audit:
python scripts\ue_gpu_asset_qa.py --uproject "<Game>.uproject" --asset "/Game/Chars/SK_Hero" --anim "/Game/Anims/AS_Walk" --out-dir output\ue_qa_hero --strict

# ArtCraft Data Optics — MaterialCraft tile-wrap, TextureCraft 3D UV-seam normals, VectorCraft 24px HUD QA:
python scripts\artcraft_qa_inspect.py --mode material --dir output\mat_export --out-dir output\optics_mat --strict
python scripts\artcraft_qa_inspect.py --mode texture --dir output\tex_export --mesh hero.glb --out-dir output\optics_tex --strict
python scripts\artcraft_qa_inspect.py --mode vector --input output\map_pin.png --out-dir output\optics_vec --strict
```

## Optional Companion MCP Suite (ArtCraft + Data Optics)

If you use the open-source **ArtCraft** desktop suite (`VectorCraft`, `MaterialCraft`, `TextureCraft`, `PhotoCraft`), each app ships a headless `*-cli` binary with a built-in `mcp` stdio server. Pair them with `skills/artcraft-data-optics/SKILL.md` (`scripts/artcraft_qa_inspect.py`) for deterministic post-cook verification across procedural tileable PBR (`MaterialCraft`), 3D active-UV & seam-normal baking (`TextureCraft`), and multi-scale HUD/minimap icons (`VectorCraft`).
