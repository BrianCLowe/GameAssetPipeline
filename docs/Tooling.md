<!-- template-version: 2.0 -->

# Game Asset Pipeline — Tooling

**Last Updated**: 2026-07-12  
**Related**: [Master_Index.md](Master_Index.md) · [Modular_Docs_Workflow.md](templates/Modular_Docs_Workflow.md) §11

---

Machine / workflow tools to **develop and run this pipeline** — not Python package pins inside future `requirements.txt` (those stay in lockfiles when added).

**Never put secrets, tokens, or license keys in this file.**

---

## Host platforms

| Platform | Notes |
|----------|--------|
| Windows | Primary host (RTX 4090 workstation). Prefer winget where possible. |
| macOS | Not primary for CUDA Comfy/Hunyuan paths |
| Linux | Viable for Comfy; not assumed for v1 |

---

## Required

| Tool | Why | Install hint | Verify |
|------|-----|--------------|--------|
| Git | Version control | winget / OS package manager | `git --version` |
| Python 3.10+ | Pipeline scripts (Comfy submit, Blender batch wrappers, QA) | [python.org](https://www.python.org/downloads/) or winget | `python --version` |
| ComfyUI | Local image/mesh generation host | Existing install on this machine; [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | ComfyUI launches; API/queue reachable *(path TBD — confirm)* |
| NVIDIA GPU + drivers | Run 3D gen models (4090 / 24 GB target) | NVIDIA Game Ready / Studio driver | GPU visible in Task Manager / `nvidia-smi` |
| Blender 4.0+ | Mesh cleanup, scale/origin, export GLB/FBX | [blender.org](https://www.blender.org/download/) | `blender --version` (or install path in PATH) |

---

## Optional

| Tool | Why | Install hint | Verify |
|------|-----|--------------|--------|
| Unreal Engine 5.3+ | Later engine handoff / visual QA in game | Epic Launcher | UE editor opens project |
| Blender MCP (e.g. blender-mcp) | Agent judgment cleanup after scripted baseline | [ahujasid/blender-mcp](https://github.com/ahujasid/blender-mcp) | MCP server lists tools with Blender running |
| CUDA toolkit (as required by models) | Some Comfy custom nodes / 3D backends | Vendor docs for pinned model | Model loads without CUDA errors |

---

## Agent skills *(user profile — not always in git)*

| Skill / pack | Host | Install location | Notes |
|--------------|------|------------------|--------|
| Agent Sprite Forge / 2D skills | Grok / Codex | `~/.grok/skills/` (or host equivalent) | 2D track for other projects; conventions may inform 3D skill layout |
| `generate3dasset` (planned) | Grok / Codex | Project `skills/` then install to profile | Not implemented yet — see [Generate3dSkill](features/Generate3dSkill.md) |

**Reload:** After installing skills, start a **new agent session**.

---

## Paths to confirm *(fill when known)*

| Item | Path / value | Notes |
|------|----------------|-------|
| ComfyUI root | *(user confirm)* | Workflows + models live under install |
| Comfy output dir | *(user confirm)* | Raw meshes/textures before Blender |
| Pipeline workspace | this repo | Scripts, contracts, exports |
| Export / package dir | *(TBD)* | Clean GLB + meta for chess pack |

---

## After tools are installed

1. Confirm ComfyUI can run an image→3D (or known test) workflow without OOM on the 4090.
2. Confirm Blender can open a sample GLB/OBJ and export GLB headless (`blender -b -P …` once scripts exist).
3. When code lands: create venv, install `requirements.txt`, run smoke tests.
4. **VRAM:** prefer **generate in Comfy → free/unload → Blender cleanup** so both don’t fight for 24 GB.

**PATH:** After installs on Windows, open a **new shell**, then re-run Verify commands.

---

## Machines

| Machine | Date | Required OK? | Notes |
|---------|------|--------------|--------|
| Brian workstation (RTX 4090) | 2026-07-12 | Partial — ComfyUI + 4090 claimed; Blender/paths to verify | Primary dev host |

---

## Instructions for AI Agents

- **“Install tooling”:** install **Required** for Windows → Verify → report pass/fail. **Optional** only if asked.
- **Do not invent tools.** Add rows only when the user adopts them.
- Ask before large admin installs or full Visual Studio-scale SDKs.
- Do not write secrets into this file.
