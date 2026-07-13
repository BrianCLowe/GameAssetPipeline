# ChessStarterPack

**Last Updated**: 2026-07-12  
**Related Understanding**: [ChessStarterPack-Understanding.md](ChessStarterPack-Understanding.md)  
**Related TODO**: [ChessStarterPack-TODO.md](ChessStarterPack-TODO.md) · [ChessStarterPack-Asset-TODO.md](ChessStarterPack-Asset-TODO.md)

---

## Overview

Style-locked **chess board + piece set** content pack for the chess/match-3 game. Primary **proving ground** for the local 3D forge and first major milestone. Delivers static GLB (and maps) the game project can import.

**Quality intent:** hero/focal tabletop — not mid-ground prop quality. Fab-style chess packs often fail when the camera is *on* the board; that failure mode is what we are avoiding.

---

## Architecture / Contract

- **Owns**: pack inventory, art direction, scale grid for board game, naming (`SM_Chess_*`), delivery folder layout for the game  
- **Does not own**: pipeline implementation (shared), match-3 rules, multiplayer  
- **Deliverables**: board + 6 piece types × 2 sides (material variants OK) + readme for import

### Inventory *(target)*

| Asset | Notes |
|-------|--------|
| Board | 8×8 readable; border optional |
| King, Queen, Rook, Bishop, Knight, Pawn | Clear silhouettes; base origin |
| Side A / Side B | Materials or color variants |

---

## Behavior (stable)

Pieces share one scale system so swapping types on a square never requires per-piece offset hacks (within small tolerance).

---

## Decisions

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-07-12 | Chess pack is first major milestone | User; beats Fab bar |
| 2026-07-12 | Hero/focal quality, not set-dressing props | Fab chess packs read as peripheral props under a direct camera |
| 2026-07-12 | Static only | PropsFirst |

---

## Dependencies

| Piece | Relationship |
|-------|--------------|
| [AssetContract](../_shared/AssetContract.md) | **Blocked by** until chess scale rules set |
| [ComfyGeneration](../_shared/ComfyGeneration.md) | Gen path |
| [BlenderPost](../_shared/BlenderPost.md) | Export path |

---

## Current status

- **In progress**: Understanding draft; art style open  
- **Blocked by**: style + scale confirm; pipeline Level 1  
- **Last reconciled with code**: —
