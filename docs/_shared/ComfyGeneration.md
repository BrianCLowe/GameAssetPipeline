# ComfyGeneration

**Last Updated**: 2026-07-12  
**Related Understanding**: [ComfyGeneration-Understanding.md](ComfyGeneration-Understanding.md)  
**Related TODO**: [ComfyGeneration-TODO.md](ComfyGeneration-TODO.md)  
**Maturity**: draft  
**Consumers**: [BlenderPost](BlenderPost.md), [ChessStarterPack](../features/ChessStarterPack.md), [Generate3dSkill](../features/Generate3dSkill.md)

---

## Overview

Local **ComfyUI-hosted** generation for mesh (+ texture) assets. Level 1 goal: one reliable image→3D path. Level 2: scripted submit/poll/download for agents.

---

## Architecture / Contract

- **Owns**: workflows, model/version pins, output folder conventions, job submit API  
- **Does not own**: cleanup, naming export, engine import  
- **Planned layout**: `workflows/*.json`, `scripts/comfy_submit.py`, outputs under a configured path (see Tooling.md)

### Pipeline stage

```text
concept image(s) → Comfy image-to-3D (+ texture) → raw mesh/maps → BlenderPost
```

---

## Behavior (stable)

*(After confirm)* Generation must be reproducible enough for pack iteration: same refs + seeds where supported; log workflow id and params in meta.

---

## Decisions

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-07-12 | Local Comfy only for core gen | LocalOpenPipeline |
| 2026-07-12 | Style-locked packs use image-first | Chess consistency |

---

## Dependencies

| Piece | Relationship |
|-------|--------------|
| [Tooling.md](../Tooling.md) | ComfyUI install + GPU |
| [AssetContract](AssetContract.md) | Class targets |

---

## Current status

- **In progress**: Design; pin model/workflow TBD  
- **Blocked by**: Understanding confirm + path inventory on machine  
- **Last reconciled with code**: —
