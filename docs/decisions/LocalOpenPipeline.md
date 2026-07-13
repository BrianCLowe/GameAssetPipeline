# Local open pipeline (not cloud subscription)

**Date**: 2026-07-12  
**Status**: accepted  
**Related**: [Master_Index.md](../Master_Index.md) · [ComfyGeneration](../_shared/ComfyGeneration.md) · [BlenderPost](../_shared/BlenderPost.md)

---

## Context

Cloud “game-ready” tools (Rodin, Meshy, Tripo, and subscription MCP orchestrators such as AI Forge MCP) meter usage or lock orchestration IP. The project goal is unlimited local iteration with agent control.

## Decision

Build an **open, local** pipeline: **ComfyUI + open 3D models + Blender (+ agent skills)**. Do not depend on paid per-asset APIs for core mesh generation. Optional commercial DCCs (Substance, Maya, Houdini) are **out of scope** for v1.

## Rationale

- Cost and privacy after hardware is owned  
- Full agent control over workflows and QA  
- Same open backends many commercial products wrap (e.g. Hunyuan3D)

## Consequences

- Quality/polish UX may lag best cloud products; contracts + cleanup + human review compensate  
- VRAM/disk ops are our problem (4090 scheduling, model storage)  
- Character auto-rig remains a separate later track
