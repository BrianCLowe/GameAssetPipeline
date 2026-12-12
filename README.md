# GameAssetPipeline

Reusable 3D art, PBR polish, game SFX mastering, and Unreal Engine 5.9 production skills & scripts — forged in production on **Chess Cascade** and structured to drop into any game project.

## Contents

```text
GameAssetPipeline/
├── README.md
├── .env.example                          # API key template (FAL_KEY, ELEVENLABS_API_KEY)
├── skills/
│   ├── ue-3d-asset-pipeline/SKILL.md          # Multi-view turnarounds, fal.ai/ComfyUI 3D, Blender 5.3, UE 5.9 import
│   ├── ue-modular-seams-and-metahuman/SKILL.md # UE 5.6-5.9 modular character, MetaHuman BlendableBody, outfit & glTF seam runbook
│   └── game-sfx-pipeline/SKILL.md             # ElevenLabs v3 PCM, atomic prompts, RMS mastering & listening QA
├── scripts/
│   ├── run_fal_3d.py                     # Paid fal.ai 3D runner (Tripo H3.1 MV, Hunyuan 3.6 MV, Rodin, Meshy)
│   ├── sfx_qa_master.py                  # Role-based active-RMS mastering, onset trim & de-harshing
│   └── run_blender.ps1                   # Blender 5.3 OptiX launcher (keeps optix7cache.db out of repo root)
└── rules/
    └── ultrawide-hud-centering.md        # 32:9 Dual-4K centered 16:9 HUD/UI safe-zone rule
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
```

## Optional Companion MCP Suite (ArtCraft)

If you use the open-source **ArtCraft** desktop suite (`VectorCraft`, `MaterialCraft`, `TextureCraft`, `PhotoCraft`), each app ships a headless `*-cli` binary with a built-in `mcp` stdio server for 3D mesh map baking/smart materials (`TextureCraft`), procedural tileable PBR (`MaterialCraft`), crisp 4K UI/vector icons (`VectorCraft`), and layered Store/key art compositing (`PhotoCraft`).
