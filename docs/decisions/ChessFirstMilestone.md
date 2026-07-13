# First major milestone: chess board + piece set

**Date**: 2026-07-12  
**Status**: accepted  
**Related**: [ChessStarterPack-Understanding.md](../features/ChessStarterPack-Understanding.md) · [AssetContract](../_shared/AssetContract.md)

---

## Context

The pipeline needs a concrete, style-locked pack to prove quality vs marketplace defaults (e.g. Fab). The user’s chess/match-3 game needs a board and pieces that look better than easily found free/paid packs.

## Decision

**First major content milestone** is a cohesive **chess board + full piece set** (king, queen, rook, bishop, knight, pawn × two sides as needed) for the chess/match-3 project — produced through (or driving) the local forge, not a generic prop crate demo only.

## Rationale

- Clear acceptance: holds up when the **camera is on the board** — Fab chess packs often look like **peripheral props**, not hero tabletop pieces  
- Forces style lock, scale consistency, and multi-asset QA early  
- Still static meshes — fits PropsFirst decision (no rigs); “prop” here means unrigged mesh class, **not** “background clutter quality”

## Consequences

- Pipeline Level 1 can still smoke-test on a single piece, but the pack is the north star  
- Art direction and reference images matter as much as mesh gen  
- Match-3 / chess game project consumes exports; this repo owns generation + cleanup conventions
