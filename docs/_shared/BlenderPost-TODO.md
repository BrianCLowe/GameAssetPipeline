# BlenderPost — TODO

**Last Updated**: 2026-07-12  
**Related Spec**: [BlenderPost.md](BlenderPost.md)  
**Related Understanding**: [BlenderPost-Understanding.md](BlenderPost-Understanding.md)

---

## Current focus

**Active task:** Confirm headless-first + collision/LOD for chess  
**Blocked by:** Understanding `draft`  
**Last session:** 2026-07-12 — bootstrap

---

## High Priority / Next Actions

- [ ] User confirms headless-first (vs MCP-first)  
- [ ] Implement `blender_post.py` skeleton: import → clean → scale → export GLB  
- [ ] Emit stub `pipeline-meta.json`  
- [ ] Smoke test on one chess piece mesh

## Medium Priority

- [ ] UV QA + Smart Project fallback  
- [ ] Optional collision convex for pieces  
- [ ] Batch folder mode for full set

## Low Priority / Future Ideas

- [ ] Blender MCP install + exception-handler docs  
- [ ] LOD ladder for Level 3

## Cross-Feature Dependencies

- Depends on AssetContract budgets  
- ChessStarterPack Asset-TODO uses this for final GLBs

## Completed

- [x] Bootstrap Understanding + draft spec (2026-07-12)
