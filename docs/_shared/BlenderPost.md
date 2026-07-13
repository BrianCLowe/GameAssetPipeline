# BlenderPost

**Last Updated**: 2026-07-12  
**Related Understanding**: [BlenderPost-Understanding.md](BlenderPost-Understanding.md)  
**Related TODO**: [BlenderPost-TODO.md](BlenderPost-TODO.md)  
**Maturity**: draft  
**Consumers**: [ChessStarterPack](../features/ChessStarterPack.md), [Generate3dSkill](../features/Generate3dSkill.md)

---

## Overview

Deterministic **Blender** cleanup and export for AI-generated meshes, enforcing [AssetContract](AssetContract.md). Optional MCP for inspection and outliers.

---

## Architecture / Contract

- **Owns**: import→clean→budget→origin→export→QA report  
- **Does not own**: generation, engine Content layout, rigging  
- **Planned entry**: `scripts/blender_post.py` invoked via `blender -b -P …`

### Layers

| Layer | Role |
|-------|------|
| Scripted recipe | Default batch path |
| Blender MCP | Inspect, parameterize, fix outliers |
| AssetContract | Hard limits |

---

## Behavior (stable)

*(After implement)* Same input + params → stable tri counts within tolerance; meta always written; fail soft with clear reason.

---

## Decisions

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-07-12 | Scripts first, MCP second | Consistency + batch |
| 2026-07-12 | Regen often beats heroic remesh | Generator quality floor |

---

## Dependencies

| Piece | Relationship |
|-------|--------------|
| [AssetContract](AssetContract.md) | **Blocked by** until budgets usable |
| [ComfyGeneration](ComfyGeneration.md) | Needs raw mesh inputs |
| [Tooling.md](../Tooling.md) | Blender install |

---

## Current status

- **In progress**: Design only  
- **Blocked by**: Understanding + AssetContract numbers  
- **Last reconciled with code**: —
