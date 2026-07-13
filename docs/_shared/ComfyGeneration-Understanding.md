# ComfyGeneration — Understanding

**Status**: draft  
**Last Updated**: 2026-07-12  
**Last reconciled with code**: —  
**Related Spec**: [ComfyGeneration.md](ComfyGeneration.md)  
**Related TODO**: [ComfyGeneration-TODO.md](ComfyGeneration-TODO.md)

---

## What this is

The **local generation stage**: ComfyUI workflows and models that turn concepts (images and/or text) into raw **3D meshes and textures** on the RTX 4090 — without cloud paid mesh APIs.

---

## What this is NOT

- NOT a full art department or concept-only 2D pipeline (2D may feed it; Sprite Forge covers sprites elsewhere)  
- NOT mesh cleanup / export (that is BlenderPost)  
- NOT an online SaaS wrapper around the same models  
- NOT a character auto-rig stage

---

## Relationship to existing work

| Existing piece | Relationship |
|----------------|--------------|
| [AssetContract](AssetContract.md) | Targets class budgets where possible; raw may exceed until Blender |
| [BlenderPost](BlenderPost.md) | Downstream consumer of mesh/texture outputs |
| [ChessStarterPack](../features/ChessStarterPack.md) | First style-locked multi-asset consumer |
| Agent Sprite Forge (external) | 2D analogue; concept images may come from similar tools |

---

## How it should work

1. Optional **concept**: single hero view or multi-view orthos for consistency (important for chess set).  
2. **Image→3D** (preferred Level 1 pin) or text→3D if quality allows.  
3. Texture pass from generator and/or retexture.  
4. Write outputs to a known folder; hand off path to BlenderPost.  
5. On silhouette failure → regen with revised prompt/refs rather than heroic cleanup.

---

## UI / UX intent

Operator UX is ComfyUI queue + agent API submit. Agent chooses workflow by asset class; no custom desktop app required for v1.

---

## Visual references

| File | Similar | Different |
|------|---------|-----------|
| *(chess style refs on ChessStarterPack)* | | |

---

## Done when

- [ ] One pinned workflow (e.g. Hunyuan3D 2.x image→mesh→texture) runs reliably on 4090  
- [ ] Documented paths for models, workflows JSON, outputs  
- [ ] Agent-submittable path (API or scripted queue) at least smoke-tested  
- [ ] Chess piece can be generated at usable silhouette quality after a few iterations

---

## Assumptions (needs user confirmation)

- [ ] Pin **Hunyuan3D 2.x** (or current best local) as first workflow  
- [ ] **Image-first** for style-locked chess set (concept → 3D)  
- [ ] Comfy models stay **outside git**; workflows JSON may be committed  
- [ ] Agent uses **API/queue** rather than only manual GUI for Level 2

---

## Confirmed with user

- [2026-07-12] — Local ComfyUI + 4090 is the generation host  
- [2026-07-12] — Avoid paid cloud gen for core path

---

## Instructions for AI Agents

Do not implement submit scripts until Understanding is `confirmed` or user waives. Prefer generate-then-cleanup VRAM split.
