# BlenderPost — Understanding

**Status**: draft  
**Last Updated**: 2026-07-12  
**Last reconciled with code**: —  
**Related Spec**: [BlenderPost.md](BlenderPost.md)  
**Related TODO**: [BlenderPost-TODO.md](BlenderPost-TODO.md)

---

## What this is

The **mesh post-processing stage**: import AI mesh → clean → scale/origin → materials → export GLB (+ optional FBX) → write QA/`pipeline-meta.json`. Default path is **deterministic headless Blender scripts**; **Blender MCP** is an optional exception/judgment layer, not the batch default.

---

## What this is NOT

- NOT the mesh generator (ComfyGeneration)  
- NOT a full retopo/rigging studio  
- NOT free-form MCP for every asset as the happy path  
- NOT UE packaging (later)

---

## Relationship to existing work

| Existing piece | Relationship |
|----------------|--------------|
| [ComfyGeneration](ComfyGeneration.md) | Upstream raw meshes |
| [AssetContract](AssetContract.md) | Hard limits and pass/fail |
| [ChessStarterPack](../features/ChessStarterPack.md) | Piece/board origin and scale critical |
| blender-mcp (optional tooling) | Interactive fixouts |

---

## How it should work

**High automation (script):**

1. Import; apply transforms  
2. Merge by distance; fix normals  
3. Decimate/remesh to budget  
4. Origin bottom-center; real-world scale  
5. Naming; basic material wiring  
6. Export GLB; write meta (tris, bounds, flags)

**Medium (agent/MCP later):** floating junk removal, collision proxy, UV Smart Project fallback, LODs.

**Weak:** animation retopo, hero UVs, auto-rig — do not promise; prefer regen.

---

## UI / UX intent

Headless CLI for batch. Optional live Blender + MCP for outliers. VRAM: run after Comfy unload when possible.

---

## Done when

- [ ] Headless script processes a sample AI mesh → GLB + meta  
- [ ] Contract checks implemented or stubbed  
- [ ] Chess piece stands correctly on a plane (origin/scale)  
- [ ] Documented MCP optional path (install later)

---

## Assumptions (needs user confirmation)

- [ ] **Headless scripts first**; MCP after baseline works  
- [ ] Collision optional for chess v1 (game may use logic board, not physics mesh)  
- [ ] No LODs in v1 script

---

## Confirmed with user

- [2026-07-12] — Blender cleanup is in design; hybrid scripts + MCP recommended  
- [2026-07-12] — Static props; no rig

---

## Instructions for AI Agents

Implement scripted baseline before MCP. Sandbox MCP if installed.
