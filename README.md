# Game Asset Pipeline (Local 3D Forge)

**Local, open-source, agent-driven 3D mesh + texture pipeline** — the 3D analogue of [Agent Sprite Forge](https://github.com/0x0funky/agent-sprite-forge). ComfyUI + open models + Blender cleanup → GLB/FBX + QA metadata. No paid per-asset cloud meter for the core path.

| | |
|--|--|
| **Status** | Design + modular docs (implementation not started) |
| **Hardware** | RTX 4090, ComfyUI |
| **First content milestone** | Chess board + piece set for a chess/match-3 game (better than Fab stock) |

## Documentation (start here)

| Doc | Purpose |
|-----|---------|
| **[docs/Master_Index.md](docs/Master_Index.md)** | Project map, features, shared foundation |
| [docs/Tooling.md](docs/Tooling.md) | Machine tools (Comfy, Blender, GPU) |
| [docs/features/ChessStarterPack-Understanding.md](docs/features/ChessStarterPack-Understanding.md) | First milestone intent (**review me**) |
| [docs/reference/LegacyDesignNotes.md](docs/reference/LegacyDesignNotes.md) | Original monolithic design note |

Modular docs use [Agentic Doc Templates](https://github.com/BrianCLowe/Agentic-Doc-Templates) under `docs/templates/`.

## Ambition (short)

1. **Level 1** — One local image→mesh→texture path + Blender post  
2. **Level 2** — Agent skill loop (`generate3dasset`) + meta  
3. **Level 3** — Budgets, batch, QA reject/retry, UE folders  
4. **Level 4** — Character/rig hybrid (not in chess milestone)

## License / attribution

Project docs structure based on [Agentic Doc Templates](https://github.com/BrianCLowe/Agentic-Doc-Templates) by Brian Lowe (CC BY 4.0).
