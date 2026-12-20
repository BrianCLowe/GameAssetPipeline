---
trigger: always_on
description: Ensure every UE plugin, subsystem UFUNCTION, CLI lens, and new feature is self-discoverable by AI agents operating over MCP or Python without access to C++ source code
---

# Plugin & Tool Agent Discoverability (Source-Less MCP/Python Standard)

Assume the AI agent driving a compiled/Fab UE plugin or CLI tool **does not have access to C++ source code** — it only sees UE Python/MCP reflection (`help(unreal.<Subsystem>)`, `UFUNCTION` tooltips), runtime self-discovery calls, and bundled `AgentSkills/`.

Whenever creating a new plugin, adding or modifying any Blueprint/Python/MCP `UFUNCTION`, adding a new `UPROPERTY` output metric, or shipping a new CLI lens:

1. **Self-Sufficient UHT / Reflection Docstrings**:
   - Every `UFUNCTION` exposed on an `UEditorSubsystem` / `UBlueprintFunctionLibrary` MUST carry a concise `/** ... */` docstring (and `ToolTip` when non-obvious) stating: **purpose**, **exact units** (`cm`, `mm`, `deg`, `0..1`), **sign convention** (e.g., `< 0` poke-through vs. `> bound` floating hover), **failure codes**, and **canonical call order**.
   - Annotate non-obvious `UPROPERTY` fields in returned `USTRUCT`s with units and pass/fail interpretation; remember UE Python strips leading `b` on `bool` properties (`bPassed` → `passed`).

2. **Runtime Self-Discovery Entry Point (`GetAgentCapabilitiesJson` / `GetAgentQuickstartGuide`)**:
   - Every agent-facing `UEditorSubsystem` MUST expose a zero-argument `GetAgentCapabilitiesJson()` (and/or `GetAgentQuickstartGuide()`) `UFUNCTION` that returns live environment facts at runtime: running UE version, GPU RHI vs. `-NullRHI` status, compiled feature flags (`ADO_WITH_*`, etc.), available tool/lens names, failure code definitions, and canonical workflows — so a source-less MCP agent can orient itself in one call.

3. **Same-Turn Bundled `AgentSkills/<skill>/SKILL.md` Sync**:
   - Ship a focused `AgentSkills/<skill>/SKILL.md` inside every plugin repository and update it **in the same turn** whenever adding new `UFUNCTION`s, lenses, presets, or failure codes.
   - Mirror updated plugin skills to workspace `.agents/skills/` (and `.cursor/skills/` where present).

4. **Fab / Binary Packaging Parity (`Config/FilterPlugin.ini`)**:
   - Ensure every distributable plugin's `Config/FilterPlugin.ini` includes `/AgentSkills/...` (and `/docs/...`, `/README.md`) so `RunUAT BuildPlugin` and Fab releases always package the agent instructions alongside compiled binaries.
