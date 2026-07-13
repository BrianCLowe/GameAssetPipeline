# AssetContract — Understanding

**Status**: draft  
**Last Updated**: 2026-07-12  
**Last reconciled with code**: —  
**Related Spec**: [AssetContract.md](AssetContract.md)  
**Related TODO**: [AssetContract-TODO.md](AssetContract-TODO.md)

---

## What this is

The **shared rules** every pipeline asset must satisfy before we call it export-ready: units/scale, naming, poly budgets, texture sizes, pivot/origin, materials, export formats, and QA pass/fail. It is the definition of “game-ready” for *this* project — a checklist, not marketing.

---

## What this is NOT

- NOT a full DCC style guide for film/VFX  
- NOT a character rig / animation standard (deferred)  
- NOT per-asset art direction (that lives on pack features like ChessStarterPack)  
- NOT a substitute for engine-specific import settings (UE packaging later)

---

## Relationship to existing work

| Existing piece | Relationship |
|----------------|--------------|
| [ComfyGeneration](ComfyGeneration.md) | Generation should aim at contract (or mark raw + post) |
| [BlenderPost](BlenderPost.md) | Enforces contract (scale, naming, export, QA report) |
| [ChessStarterPack](../features/ChessStarterPack.md) | First consumer; may tighten style/scale for board game units |
| [LegacyDesignNotes](../reference/LegacyDesignNotes.md) | Source design for checklist items |

---

## How it should work

1. Agent or human fills a short **brief** (style, scale, budget, export) from natural language.  
2. Pipeline stages read the contract defaults for the **asset class** (prop, board tile, piece, …).  
3. Blender post + QA script compare output to hard limits → `pipeline-meta.json` pass/fail.  
4. Fail → regen in Comfy vs remesh vs human flag (policy in contract).

---

## UI / UX intent

N/A as product UI. Machine-readable contract may live as markdown + JSON schema later. Agents surface fail reasons in plain language.

---

## Visual references

| File | Similar (borrow) | Different (our idea) |
|------|------------------|----------------------|
| *(add board/piece refs under features/assets)* | | |

---

## Done when *(acceptance)*

- [ ] Documented defaults for **static props** (units, max tris, texture max, naming, origin)  
- [ ] Chess piece / board class overrides or examples exist  
- [ ] Fail modes documented: regen vs remesh vs human  
- [ ] `pipeline-meta.json` field list agreed (even if schema not coded)

---

## Assumptions (needs user confirmation)

- [ ] Units: centimeters (UE-friendly) unless you prefer meters  
- [ ] Primary export: **GLB** first; FBX optional  
- [ ] LODs: **none required** for chess v1; optional later  
- [ ] Collision: simple box/convex for board/pieces only if gameplay needs it  
- [ ] Naming prefix: e.g. `SM_Chess_*` / `SM_Prop_*`

---

## Confirmed with user

- [2026-07-12] — First content milestone is chess board + pieces (static).  
- [2026-07-12] — Local open pipeline; no paid gen dependency for core path.  
- [2026-07-12] — No character rigging in v1.

---

## Instructions for AI Agents

- Draft here first; **do not implement** contract enforcement code until status is `confirmed` or user waives.  
- After confirm, graduate hard numbers into [AssetContract.md](AssetContract.md).
