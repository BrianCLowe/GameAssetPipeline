# ChessStarterPack — Understanding

**Status**: draft  
**Last Updated**: 2026-07-12  
**Last reconciled with code**: —  
**Related Spec**: [ChessStarterPack.md](ChessStarterPack.md)  
**Related TODO**: [ChessStarterPack-TODO.md](ChessStarterPack-TODO.md) · [ChessStarterPack-Asset-TODO.md](ChessStarterPack-Asset-TODO.md)

---

## What this is

The **first major content milestone**: a cohesive **chess board + full piece set** for Brian’s **chess / match-3 hybrid** game — produced with the local forge (Comfy + Blender) so the set holds up when the **camera is on the board**, not only as distant set dressing. Static meshes, shared art direction, consistent scale so pieces read clearly on a match-3 / board UI and in 3D.

**Quality bar vs Fab:** Marketplace chess packs often look like **background props** (fine at a glance in a room, soft/generic up close). Ours should feel like **hero tabletop pieces** — silhouettes, materials, and detail that survive a direct camera stare.

---

## What this is NOT

- NOT a generic “crate prop” demo only (pipeline smoke tests may use a single piece, but the milestone is the full pack)  
- NOT animated / rigged characters or moving piece armatures  
- NOT a complete match-3 game implementation (that lives in the game project; this repo delivers **assets**)  
- NOT a photoreal tournament chess set unless art direction says so — style should fit **the game**, not FIDE stock photos by default  
- NOT a paid Meshy/Rodin production run

---

## Relationship to existing work

| Existing piece | Relationship |
|----------------|--------------|
| [AssetContract](../_shared/AssetContract.md) | Scale, budgets, naming, pivots for pieces/board |
| [ComfyGeneration](../_shared/ComfyGeneration.md) | Generates meshes/textures under style refs |
| [BlenderPost](../_shared/BlenderPost.md) | Cleanup, origin on base, export GLB |
| [Generate3dSkill](Generate3dSkill.md) | Later automation; pack can be semi-manual first |
| Chess/match-3 game project (external) | **Consumer** of final GLBs / materials |
| Fab stock packs | **Quality bar to beat**, not source of truth |

---

## How it should work

1. Lock **art direction** (stylized vs semi-real, materials, color language for two sides).  
2. Collect or generate **reference images** (board top-down + orthos; each piece type).  
3. Establish **scale grid**: square size, piece heights relative to king, base footprint.  
4. Generate / iterate pieces (start with pawn + king + knight as hard silhouettes).  
5. BlenderPost: uniform bases, origin at base center, matching material slots.  
6. Board: 8×8 readable squares, optional frame/border; low enough poly for UI/3D hybrid if needed.  
7. Export pack + meta; drop into game project; visual compare vs Fab baseline.

**Sides:** light / dark (or game faction colors) — same meshes, material/color variants preferred over two full gen passes when possible.

---

## UI / UX intent

In-game: the board is often **what the player is looking at** (not a prop on a shelf behind them). Pieces must **read at a glance** for match-3 / chess patterns **and** still look intentional in close-ish 3D (materials, edges, proportion) — not “good enough for mid-ground clutter.”

Prefer clean silhouettes (especially knight) over noisy AI greeble. Detail should be **legible and authored-looking**, not muddy baked noise that falls apart when framed large.

---

## Visual references

Drop files under `docs/features/assets/` and fill similar vs different.

| File | Similar (borrow) | Different (our idea) |
|------|------------------|----------------------|
| *(add Fab screenshots / mood refs)* | readability of classic chess silhouettes | style unique to our game; better than stock Fab |
| *(add game UI mock if any)* | board footprint in UI | 3D mesh pack fidelity |

---

## Done when *(acceptance)*

- [ ] Full set: K, Q, R, B, N, P — both sides presentable (meshes + materials)  
- [ ] Board mesh (or modular squares) usable in game project  
- [ ] Consistent scale/pivots: pieces sit on squares without hand-fixing each type  
- [ ] Subjective bar: **holds up as hero tabletop** under a camera aimed at the board — not “background prop” quality like typical Fab chess packs  
- [ ] Each export has meta or checklist pass under AssetContract  
- [ ] Documented prompt/ref recipe so set can be regenerated or extended

---

## Assumptions (needs user confirmation)

- [ ] Art style: **stylized** vs semi-real vs low-poly cute — *unspecified; needs your call*  
- [ ] Engine consumer: **UE5** vs other — *likely UE; confirm*  
- [ ] Board: single mesh vs 64 tiles vs hybrid  
- [ ] Match-3 needs: any extra piece types or only standard 6?  
- [ ] Two-color via materials only vs dual geometry  
- [ ] Priority order of pieces if phased (suggest: pawn → king → knight → rest → board)

---

## Confirmed with user

- [2026-07-12] — First major milestone is chess board + pieces for chess/match-3 game  
- [2026-07-12] — Goal is better than Fab stock assets  
- [2026-07-12] — Fab chess assets felt like **props for the periphery**, not something the camera points at directly; our set must work as **primary focal** board/pieces  
- [2026-07-12] — Static meshes; local open pipeline

---

## Instructions for AI Agents

- Do not start mass generation until art style + scale assumptions are confirmed (or user waives).  
- Prefer one hero piece quality bar before full set.  
- Persist any user-provided refs under `docs/features/assets/`.
