# Generate3dSkill

**Last Updated**: 2026-07-12  
**Related Understanding**: [Generate3dSkill-Understanding.md](Generate3dSkill-Understanding.md)  
**Related TODO**: [Generate3dSkill-TODO.md](Generate3dSkill-TODO.md)

---

## Overview

Agent skill packaging the local forge loop. Target name: **`generate3dasset`**. Ships after or alongside Level 1 path stability.

---

## Architecture / Contract

- **Owns**: NL → plan → invoke scripts → summarize QA  
- **Does not own**: model weights, Blender algorithms  
- **Planned path**: `skills/generate3dasset/SKILL.md` + thin wrappers around `scripts/`

---

## Decisions

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-07-12 | Skill is Level 2; chess can start semi-manual | Quality first |

---

## Dependencies

| Piece | Relationship |
|-------|--------------|
| [ComfyGeneration](../_shared/ComfyGeneration.md) | **Blocked by** submit path `usable` |
| [BlenderPost](../_shared/BlenderPost.md) | **Blocked by** script `usable` |
| [AssetContract](../_shared/AssetContract.md) | Brief + QA |

---

## Current status

- **In progress**: Design only  
- **Blocked by**: Level 1 scripts  
- **Last reconciled with code**: —
