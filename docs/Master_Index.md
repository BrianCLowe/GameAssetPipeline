<!-- template-version: 2.0 -->

# Game Asset Pipeline — Master Index

**Purpose**: Single entry point for **this project's** documentation — overview, locations, and Document Map. Read only the files relevant to the current task.

**Template version**: 2.0 *(from Agentic Doc Templates)*  
**Workflow version**: 2.0 *(must match `templates/Modular_Docs_Workflow.md`)*

## 1. Project Overview

**Game Asset Pipeline** (Local 3D Forge) is an **open-source, offline, agent-driven** pipeline for game-ready 3D meshes and textures — the 3D analogue of [Agent Sprite Forge](https://github.com/0x0funky/agent-sprite-forge). Generation runs on **local ComfyUI** (e.g. Hunyuan3D-class models); cleanup and export run in **Blender** (deterministic scripts first; optional Blender MCP for judgment). Output is **GLB/FBX + PBR maps + QA metadata**, not a paid cloud meter.

**Status:** Design / docs bootstrap — **no pipeline implementation yet.**  
**Hardware:** RTX 4090 (24 GB), ComfyUI installed.  
**First major content milestone:** a **chess board + full piece set** for a chess/match-3 hybrid game, nicer than stock Fab packs — static props, style-locked pack.

**Honest success bar:** usable offline assets for props, weapons, env pieces, and many stylized static meshes after cleanup + light review. **Not** (yet): zero-touch AAA hero characters with perfect topo, UVs, and production rigs.

### 1.1 Project Profile

| Field | Value |
|-------|--------|
| **Project type** | Game content pipeline (local AI + Blender → engine assets) |
| **TODO labels** | **Pipeline** (core systems/scripts) · **Asset** (content packs) — skip InEditor until UE packaging |
| **Engine / stack** | ComfyUI + local 3D models · Blender 4.x · agent skills (Grok/Codex) · UE5 later |
| **Game extensions** | Use Pipeline / Asset TODO suffixes; Workflow §7 InEditor deferred |

## 2. Key Locations & At a Glance

### 2.1 Key Locations

| Path | Purpose |
|------|---------|
| `docs/` | Specs, architecture, tracking |
| `docs/_shared/` | Pipeline foundation (contract, Comfy, Blender post) |
| `docs/_shared/assets/` | Screenshots for shared components |
| `docs/features/` | Milestone packs + agent skill surface |
| `docs/features/assets/` | Style refs for packs (chess board/pieces) |
| `docs/reference/visuals/` | Loose inspiration |
| `docs/reference/LegacyDesignNotes.md` | Original monolithic design note (pre-bootstrap) |
| `docs/Tooling.md` | Machine tools — install on a new machine |
| `docs/decisions/` | Cross-cutting decisions |
| `docs/templates/` | Agentic Doc Templates pack (do not put project content here) |
| `skills/`, `scripts/`, `workflows/` | Target code layout (not created yet) |

### 2.2 At a Glance

- **Simplicity:** short doc actions; agents follow `templates/Modular_Docs_Workflow.md`.
- **Foundation first:** `_shared/` Comfy + Blender + AssetContract before pack polish.
- **Understanding** is `draft` until you confirm — agents should not implement pipeline code until confirmed (or you waive).
- **Chess pack** is the first *content* proving ground; it consumes the shared pipeline.
- Full rules: [`templates/Modular_Docs_Workflow.md`](templates/Modular_Docs_Workflow.md).

## 3. Document Map

### 3.0 Note-type exceptions *(registry)*

| Component / Feature | Omitted note types | Recorded |
|---------------------|-------------------|----------|
| *(none yet)* | | |

**Default:** Spec + Understanding + core (Pipeline) TODO. Asset-TODO when content work applies. InEditor TODOs only when UE packaging starts.

### 3.1 Shared / Core Components

| Component | Maturity | Spec | Understanding | Pipeline TODO | Asset TODO |
|-----------|----------|------|---------------|---------------|------------|
| AssetContract | draft | [_shared/AssetContract.md](_shared/AssetContract.md) | [_shared/AssetContract-Understanding.md](_shared/AssetContract-Understanding.md) | [_shared/AssetContract-TODO.md](_shared/AssetContract-TODO.md) | — |
| ComfyGeneration | draft | [_shared/ComfyGeneration.md](_shared/ComfyGeneration.md) | [_shared/ComfyGeneration-Understanding.md](_shared/ComfyGeneration-Understanding.md) | [_shared/ComfyGeneration-TODO.md](_shared/ComfyGeneration-TODO.md) | — |
| BlenderPost | draft | [_shared/BlenderPost.md](_shared/BlenderPost.md) | [_shared/BlenderPost-Understanding.md](_shared/BlenderPost-Understanding.md) | [_shared/BlenderPost-TODO.md](_shared/BlenderPost-TODO.md) | — |

**Maturity:** `draft` · `usable` · `stable`.

### 3.2 Features & Modules

| Feature | Spec | Understanding | Pipeline TODO | Asset TODO |
|---------|------|---------------|---------------|------------|
| ChessStarterPack | [features/ChessStarterPack.md](features/ChessStarterPack.md) | [features/ChessStarterPack-Understanding.md](features/ChessStarterPack-Understanding.md) | [features/ChessStarterPack-TODO.md](features/ChessStarterPack-TODO.md) | [features/ChessStarterPack-Asset-TODO.md](features/ChessStarterPack-Asset-TODO.md) |
| Generate3dSkill | [features/Generate3dSkill.md](features/Generate3dSkill.md) | [features/Generate3dSkill-Understanding.md](features/Generate3dSkill-Understanding.md) | [features/Generate3dSkill-TODO.md](features/Generate3dSkill-TODO.md) | — |

### 3.3 Project-Level Work

| Area | TODO File |
|------|-----------|
| Project-wide asset / content backlog | [Project-Asset-TODO.md](Project-Asset-TODO.md) |

### 3.4 Reference, Decisions, Tooling & Legacy

| Document | Description |
|----------|-------------|
| [Tooling.md](Tooling.md) | Machine / workflow tools |
| [decisions/LocalOpenPipeline.md](decisions/LocalOpenPipeline.md) | Local open stack vs cloud paid forge |
| [decisions/PropsFirstNoRig.md](decisions/PropsFirstNoRig.md) | Static props first; rigging deferred |
| [decisions/ChessFirstMilestone.md](decisions/ChessFirstMilestone.md) | Chess board + pieces as first major pack |
| [reference/LegacyDesignNotes.md](reference/LegacyDesignNotes.md) | Pre-bootstrap design dump |
| [reference/visuals/](reference/visuals/) | Style inspiration drops |

## 4. Quick Start

1. Read this file — pick foundation (Path A) or ChessStarterPack (Path B).
2. Follow [`templates/Modular_Docs_Workflow.md`](templates/Modular_Docs_Workflow.md).
3. **You:** review draft Understandings (especially Chess + AssetContract); set `confirmed` when scope is right.
4. End sessions by updating the active TODO **Current focus**.

**Suggested order:** confirm AssetContract + ChessStarterPack Understanding → Level 1 Comfy path → BlenderPost headless → produce board + pieces → then Generate3dSkill automation.

**Agents:** Full procedure in `Modular_Docs_Workflow.md`. Optional rule install: `templates/agent/RULE_INSTALL.md`.
