# Game Asset Pipeline (Local 3D Forge) — Legacy design note

> **Archived 2026-07-12.** Live docs start at [../Master_Index.md](../Master_Index.md). Kept for history and detail not yet graduated into modular files.

Discussion and design notes for a **local, agent-driven 3D mesh + texture pipeline** — the 3D analogue of [Agent Sprite Forge](https://github.com/0x0funky/agent-sprite-forge), built around ComfyUI, local models, Blender cleanup (including Blender MCP), and game-engine handoff (Unreal / Unity).

**Status:** Design only (no implementation yet).  
**Hardware context:** RTX 4090, ComfyUI installed.  
**Related tooling:** Agent Sprite Forge skills (2D) already in use for Blight; this repo is the 3D track.

---

## 1. Goal

Build something *like* Agent Sprite Forge for 3D:

| Layer | Sprite Forge (2D) | This pipeline (3D) |
|-------|-------------------|--------------------|
| Orchestration | Agent skill (`SKILL.md`) | Agent skill(s), e.g. `generate3dasset` |
| Generation | Cloud / built-in image gen | **Local ComfyUI** + open 3D models |
| Cleanup | Pillow / numpy scripts | **Blender** (scripts + **Blender MCP**) |
| Output | PNG sheets, maps, metadata | GLB / FBX, PBR maps, QA metadata |
| Engine handoff | Godot / Unity wiring | UE5 / Unity packaging (later) |

**Success bar (honest):**  
Usable offline assets for **props, weapons, environment pieces, and many stylized creatures**, after automated cleanup + light review.  
**Not** (yet): zero-touch AAA hero characters with perfect topo, UVs, and production rigs.

---

## 2. Why this is viable now

- Local image/text → 3D has matured (e.g. **Hunyuan3D 2.x**, InstantMesh-class, TripoSR/TripoSG-class, Trellis / splat paths, retexture workflows).
- **ComfyUI** is a practical host for those models and for batch/API workflows.
- **RTX 4090 (24 GB)** is enough for full shape + texture pipelines that recommend ~12–20+ GB VRAM.
- **Blender MCP** lets an agent inspect and fix meshes in a live DCC session — the missing “judgment” layer that 2D chroma-key scripts don’t need as much.
- Cloud tools (Meshy, Tripo Studio, etc.) still win on polish/rigging UX; local wins on **cost, privacy, unlimited iteration, and agent control**.

---

## 3. What “game-ready” means here

Treat “game-ready” as a **checklist we define**, not marketing copy.

### Typical expectations

- Reasonable polycount (or LODs)
- Usable topology (not necessarily perfect game edge flow)
- Working UVs (or smart-project fallback after QA fail)
- Albedo / normal / roughness (PBR) where needed
- Correct scale, pivot, naming, material slots
- Characters (later): skeleton, weights, animations — hybrid path

### Asset class realism

| Asset class | Local quality | Notes |
|-------------|---------------|--------|
| Props, crates, rocks, weapons | Strong | Best ROI first |
| Environment / modular kits | Good | Needs art direction + reuse rules |
| Creatures / monsters (static) | Good–mixed | Geometry often OK; animation readiness separate |
| Humanoid heroes (rigged) | Weak without extras | Gen → remesh → Mixamo/auto-rig → manual fix |
| Style-locked multi-asset packs | Hard | Refs, prompt contracts, QA gates |

---

## 4. Proposed end-to-end pipeline

```text
[1] Brief / contract
    style, scale (cm/m), poly budget, PBR needs, naming, engine target

[2] Concept (optional, Comfy)
    multi-view orthos or single hero shot for consistency

[3] Geometry (Comfy / local model)
    image-to-3D or multi-view-to-3D

[4] Texture (Comfy / local model)
    baked from generator and/or retexture pass

[5] Mesh post (Blender)
    remesh / decimate, UV check, scale + origin,
    materials, export GLB/FBX

[6] Engine packaging (later)
    UE import rules, LODs, collision, Content folder layout

[7] QA metadata
    polycount, bounds, texture sizes, pipeline-meta.json, pass/fail
```

### Stage ownership

| Stage | Primary tool | Agent role |
|-------|--------------|------------|
| Brief | Skill + contract markdown | Fill contract from natural language |
| Concept / mesh / texture | ComfyUI workflows + API | Choose workflow, submit job, fetch outputs |
| Cleanup | Blender scripts **and/or** Blender MCP | Inspect, parameterize, fix outliers, visual QA |
| Package | Scripts / UE MCP (optional later) | Naming, folders, import conventions |
| QA | Scripts + agent | Reject/retry vs contract |

---

## 5. Blender cleanup pass (including MCP)

### Assumption (confirmed in discussion)

A **model cleanup pass in Blender** is part of the design. Blender MCP is a strong fit for agent-driven cleanup, not only for manual artist work.

### What cleanup should do well (high automation)

- Import AI mesh; apply transforms
- Merge by distance / remove doubles
- Recalculate normals; fix inverted faces
- Decimate / remesh to poly budget
- Set origin (bottom center / bounds center) and real-world scale
- Clean empties; naming convention (`SM_Prop_Crate_01`)
- Basic material slots + texture wiring
- Export GLB (and FBX if needed)
- Report: tri count, dimensions, non-manifold flags, texture sizes

### Medium automation (agent judgment)

- Density tuning after visual inspect
- Separate floating garbage geometry
- Simple collision proxy (box / convex hull)
- LOD ladder (full / half / quarter)
- UV QA → Smart Project fallback if broken

### Weak / do not over-promise

- True animation-friendly retopology
- Hero-grade hand UVs
- Perfect auto-rig for complex characters
- Fixing deep generator failures (often better to **regen** in Comfy)

### Scripts + MCP hybrid (recommended)

| Layer | Role |
|-------|------|
| Deterministic Blender recipe | Default path: import → clean → budget → export (batch-friendly) |
| Blender MCP agent | Inspect, choose parameters, fix outliers, viewport QA, naming |
| Skill / contract | Hard limits (max tris, scale, export set) |

Free-form MCP for every asset is slower and less consistent than a **scripted baseline + MCP exception handler**.

### Practical caveats

1. Many Blender MCPs expect a **running Blender** + addon connection (great interactive; headless scripts better for pure batch).
2. MCP that executes Blender Python is powerful — treat like a local shell; use a dedicated project workspace.
3. **VRAM:** Comfy generation and heavy Blender viewport can contend on one 4090 — generate first, then cleanup, or free VRAM between stages.
4. Cleanup does not invent missing silhouette quality; bad source mesh → regen often beats heroic remesh.

**MCP flavors (for later install decisions):** community [blender-mcp](https://github.com/ahujasid/blender-mcp) (widely used, Python exec, scene ops); Blender Lab MCP (inspect/docs/rename/analyze oriented). Either can drive cleanup via Blender’s Python API.

---

## 6. Conceptual repo / skill layout

Not implemented yet — target shape when we build:

```text
GameAssetPipeline/   (or agent-mesh-forge clone pattern)
  README.md                 ← this document
  docs/
    asset-contract.md       ← scale, style, budgets, naming
    cleanup-checklist.md    ← pass/fail gates before export
    comfy-workflows.md      ← which graphs for which asset types
  skills/
    generate3dasset/        ← NL → plan → run pipeline
    retexture3d/            ← existing mesh + image → PBR
    package_ue/             ← UE folder/naming/LOD conventions
  scripts/
    comfy_submit.py         ← fire workflow, poll, download
    blender_post.py         ← remesh, scale, export (deterministic)
    qa_report.py            ← poly/UV/texture checks
  workflows/
    hunyuan_image_to_3d.json
    concept_multiview.json
  references/
    examples/               ← golden assets + expected meta
```

---

## 7. Ambition levels (phased)

| Level | Scope | Outcome |
|-------|--------|---------|
| **1 — Prove it** | One Comfy image→mesh→texture path; manual export into UE | Quality bar known |
| **2 — Forge skeleton** | Agent skill: brief → Comfy → Blender post → `pipeline-meta.json` + GLB | Repeatable offline loop |
| **3 — Production-ish** | Budgets, LODs, materials, batch, retexture mode, UE folders, QA reject/retry | Indie prop pipeline |
| **4 — Character track** | Separate humanoid path: remesh → auto-rig → anim library | Hybrid, not pure auto |

**Recommended start:** Level 1–2 on **props only**, not characters.

---

## 8. Comparison to cloud “game-ready” tools

| Dimension | Local forge (this) | Cloud (Meshy / Tripo / etc.) |
|-----------|--------------------|------------------------------|
| Cost per asset | Near zero after hardware | Per-gen / subscription |
| Privacy / offline | Yes | No |
| Agent control | Full (Comfy + Blender + skills) | Limited APIs |
| Rigging / polish UX | Weaker; more DIY | Often better out of box |
| Consistency at scale | Harder; needs contracts + QA | Still hard; better UIs |
| Customization | High | Medium |

---

## 9. Open questions (continue here)

Use this section as the working backlog for the next design sessions.

### Product / scope

- [ ] Primary engine target first: **UE5 only**, Unity, or engine-agnostic GLB?
- [ ] First asset domain: props only? weapons? env modular? stylized creatures?
- [ ] Art style constraints (stylized vs semi-real) and reference workflow?
- [ ] How “automatic” vs human-in-the-loop for v1?

### Generation (ComfyUI)

- [ ] Which models/workflows pin first (Hunyuan3D 2.x? multi-view? retexture-only)?
- [ ] Image-first (concept → 3D) vs text-first vs both?
- [ ] Where do Comfy models and outputs live on disk (paths, disk budget)?
- [ ] API vs manual queue for agent integration?

### Cleanup (Blender)

- [ ] Default cleanup recipe parameters (poly budgets by asset type)?
- [ ] MCP interactive vs headless script priority for v1?
- [ ] Collision: none / simple primitives / auto convex for props?
- [ ] LOD policy for v1 (none vs 2–3 levels)?

### Contracts & QA

- [ ] Draft **asset contract** (scale units, naming, max tris, texture sizes, export formats).
- [ ] Draft **cleanup checklist** (manifold, normals, origin, materials).
- [ ] Fail modes: regen vs remesh vs human flag?

### Agent surface

- [ ] Skill name(s) and when they trigger (Grok / Codex skills layout).
- [ ] How this relates to existing Sprite Forge skills (shared conventions? separate product)?
- [ ] Optional later: Unreal MCP after Blender export.

### Ops

- [ ] VRAM scheduling between Comfy and Blender on one 4090.
- [ ] Security model for Blender MCP (workspace sandbox).
- [ ] Git: what is committed (workflows, scripts, meta) vs ignored (weights, raw dumps).

---

## 10. Session log

| Date | Notes |
|------|--------|
| 2026-07-12 | Initial discussion: Sprite Forge analogue for local 3D; ComfyUI + 4090; game-ready expectations; pipeline stages; Blender MCP as cleanup brain; hybrid scripts + MCP; props-first ambition levels. This folder + README created to continue design. |

---

## 11. Next conversation prompt

Suggested focus for the next session in this folder:

1. Draft a minimal **asset contract** + **cleanup checklist** for props.  
2. Pick Level 1 stack: one Comfy workflow + one Blender post path.  
3. Decide MCP vs headless priority for first cleanup implementation.  
4. Name the skill and define agent inputs/outputs (`pipeline-meta.json` shape).

---

*This document is a design working note, not an implementation plan with tasks/tickets. Expand with decisions as they land.*
