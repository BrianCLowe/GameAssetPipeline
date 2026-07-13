# AssetContract

**Last Updated**: 2026-07-12  
**Related Understanding**: [AssetContract-Understanding.md](AssetContract-Understanding.md)  
**Related TODO**: [AssetContract-TODO.md](AssetContract-TODO.md)  
**Maturity**: draft  
**Consumers**: [ChessStarterPack](../features/ChessStarterPack.md), [Generate3dSkill](../features/Generate3dSkill.md), [BlenderPost](BlenderPost.md)

---

## Overview

Shared **export-ready contract** for local forge outputs. Numbers below are **proposed defaults** until Understanding is confirmed — treat as draft.

---

## Architecture / Contract

- **Owns**: scale units, naming, poly/texture budgets by class, pivot rules, export formats, QA metadata shape, fail policy  
- **Does not own**: art style per pack, Comfy model choice, engine import folders  
- **Public surface** (planned): markdown contract + optional JSON schema; `pipeline-meta.json` on each export

### Proposed defaults *(draft)*

| Rule | Proposed value |
|------|----------------|
| Units | Centimeters |
| Prop max tris | 20k (placeholder) |
| Chess piece max tris | 8k (placeholder) |
| Board max tris | 30k (placeholder) |
| Texture max | 2K for hero pieces/board; 1K for pawns if batch |
| Origin | Bottom center of bounds (pieces stand on board) |
| Export | GLB required; FBX optional |
| Materials | Single material slot OK for v1; albedo (+ normal/rough if present) |
| LODs | None for chess v1 |
| Meta | `pipeline-meta.json`: name, class, tris, bounds, textures, pass/fail, notes |

### Fail policy *(draft)*

| Failure | Action |
|---------|--------|
| Silhouette / wrong identity | **Regen** in Comfy |
| Over budget / messy topo | **Remesh/decimate** in Blender |
| UV broken | Smart Project fallback once; else human flag |
| Contract unknown | Human flag |

---

## Decisions

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-07-12 | Checklist-defined game-ready | Avoid cloud marketing language |
| 2026-07-12 | Static mesh contract first | PropsFirst decision |

---

## Dependencies

| Piece | Relationship |
|-------|--------------|
| [BlenderPost](BlenderPost.md) | Enforces and reports |
| [ComfyGeneration](ComfyGeneration.md) | Produces raw inputs |

---

## Current status

- **In progress**: Draft defaults pending user confirm on units/budgets  
- **Blocked by**: Understanding review  
- **Last reconciled with code**: —
