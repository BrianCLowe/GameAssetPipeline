# Generate3dSkill — Understanding

**Status**: draft  
**Last Updated**: 2026-07-12  
**Last reconciled with code**: —  
**Related Spec**: [Generate3dSkill.md](Generate3dSkill.md)  
**Related TODO**: [Generate3dSkill-TODO.md](Generate3dSkill-TODO.md)

---

## What this is

The **agent skill surface** (e.g. `generate3dasset`) that turns natural language into: brief/contract → Comfy job → BlenderPost → GLB + `pipeline-meta.json`. 3D analogue of Agent Sprite Forge’s skill-driven loop.

---

## What this is NOT

- NOT the Comfy models themselves  
- NOT a cloud orchestration subscription product  
- NOT required for Level 1 (manual Comfy + Blender is OK to prove quality)  
- NOT character rigging automation

---

## Relationship to existing work

| Existing piece | Relationship |
|----------------|--------------|
| Sprite Forge skills (external) | Pattern reference for skill layout |
| [ComfyGeneration](../_shared/ComfyGeneration.md) | Invokes |
| [BlenderPost](../_shared/BlenderPost.md) | Invokes |
| [AssetContract](../_shared/AssetContract.md) | Fills and checks |
| [ChessStarterPack](ChessStarterPack.md) | Early consumer of semi-auto loop |

---

## How it should work

1. User: “make a stylized chess pawn, 4 cm base, under 8k tris”  
2. Skill writes/fills contract snippet  
3. Submit Comfy workflow; wait; fetch  
4. Run BlenderPost  
5. Report pass/fail + paths  

Level 2 ambition; Level 1 can be manual.

---

## Done when

- [ ] Skill folder + SKILL.md installable for Grok/Codex  
- [ ] End-to-end offline loop on one prop/piece  
- [ ] Failures explained with regen/remesh guidance

---

## Assumptions (needs user confirmation)

- [ ] Skill name: `generate3dasset`  
- [ ] Hosts: Grok Build + optionally Codex  
- [ ] Level 1 manual OK before skill exists

---

## Confirmed with user

- [2026-07-12] — Agent-driven local forge is the product shape  
- [2026-07-12] — Chess pack is first content milestone (skill may lag gen quality)

---

## Instructions for AI Agents

Prefer proving Comfy+Blender manually for chess quality before heavy skill automation unless user wants skill-first.
