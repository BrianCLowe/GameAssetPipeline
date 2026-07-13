# Static props first — no character rigging in v1

**Date**: 2026-07-12  
**Status**: accepted  
**Related**: [Master_Index.md](../Master_Index.md) · [ChessStarterPack](../features/ChessStarterPack.md)

---

## Context

Full character pipelines (retopo, weights, animation, ABP) are a different product surface. UE MetaHuman auto-rig is humanoid-centric; open auto-rig (UniRig, Mixamo, etc.) is hybrid and late-stage.

## Decision

**Level 1–2 and first content milestone ship static meshes only** (props / board / pieces). No skeleton, skin weights, or animation generation in the core forge loop.

## Rationale

- Best ROI on local image→3D today  
- Chess board and pieces need no skeletal animation for tabletop/board presentation  
- Avoids promising “game-ready characters” we cannot deliver offline yet

## Consequences

- Rigging/characters = Level 4 hybrid track later  
- Collision and LODs for props are in scope before rigs  
- Pieces may still need clear pivots and uniform scale for board placement
