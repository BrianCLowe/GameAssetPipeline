#!/usr/bin/env python3
"""Fail when agent-facing docs or script usage text cite a missing path or CLI flag.

Fix: update the documented command to a real `scripts/...` path and a flag that
the target script's argparse actually accepts, or add the missing flag/path.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DOC_GLOBS = (
    "README.md",
    ".env.example",
    "skills/**/*.md",
    "rules/**/*.md",
    "docs/**/*.md",
    "scripts/**/*.py",
    "scripts/**/*.ps1",
)

PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])(?:"
    r"scripts[/\\][A-Za-z0-9_./\\-]+\.(?:py|ps1|json|txt)"
    r"|skills[/\\][A-Za-z0-9_.-]+[/\\]SKILL\.md"
    r"|rules[/\\][A-Za-z0-9_.-]+\.md"
    r"|docs[/\\]agent-data-optics-plan\.md"
    r")"
)
STALE_PATH_RE = re.compile(r"ArtSource[/\\]Scripts[/\\][A-Za-z0-9_.-]+")
INVOCATION_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])(?:python(?:3)?(?:\.exe)?\s+)?"
    r"((?:scripts[/\\])?(?:[A-Za-z0-9_.-]+[/\\])*[A-Za-z0-9_.-]+\.py)"
)
FLAG_RE = re.compile(r"(--[A-Za-z0-9][A-Za-z0-9_-]*)")
TOKEN_RE = re.compile(r"`+|\"[^\"]*\"|'[^']*'|\S+")
STOP_TOKEN_RE = re.compile(r"^[|,;:→)\]}]|^\(")

LENS_TO_SCRIPT = {
    "material": "artcraft_qa_inspect.py",
    "texture": "artcraft_qa_inspect.py",
    "vector": "artcraft_qa_inspect.py",
    "ui": "artcraft_qa_inspect.py",
    "edit_drift": "artcraft_qa_inspect.py",
    "turnaround": "artcraft_qa_inspect.py",
    "mesh": "mesh_qa_inspect.py",
    "gate1": "mesh_qa_inspect.py",
    "ue_gpu": "ue_gpu_asset_qa.py",
    "gate2": "ue_gpu_asset_qa.py",
    "character": "learned_optics.py",
}

# data_optics.py forwards unknown flags; it has no argparse of its own.
SKIP_FLAG_SCRIPTS = {"data_optics.py"}
IMPLICIT_FLAGS = {"--help", "-h"}


SKIP_DIR_NAMES = {"Output", "__pycache__"}


def _is_skipped(path: Path) -> bool:
    rel_parts = path.relative_to(REPO).parts
    return any(part in SKIP_DIR_NAMES or (part.startswith(".") and part != ".env.example") for part in rel_parts)


def iter_docs() -> list[Path]:
    files: list[Path] = []
    for pattern in DOC_GLOBS:
        files.extend(REPO.glob(pattern))
    return sorted({p for p in files if p.is_file() and not _is_skipped(p)})


def unfold_continuations(text: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    buf = ""
    for line in lines:
        raw = line.rstrip()
        continued = raw.endswith("\\") or (
            raw.endswith("`")
            and raw.count("`") % 2 == 1
            and (bool(buf) or "python" in raw or ".py" in raw)
        )
        if continued:
            buf += raw[:-1] + " "
            continue
        out.append(buf + line)
        buf = ""
    if buf:
        out.append(buf)
    joined: list[str] = []
    for line in out:
        stripped = line.lstrip()
        if (
            joined
            and line != stripped
            and (stripped.startswith("[--") or bool(re.match(r"--[A-Za-z0-9]", stripped)))
            and ".py" in joined[-1]
        ):
            joined[-1] = joined[-1].rstrip() + " " + stripped
            continue
        joined.append(line)
    return "\n".join(joined)


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _parser_prog(call: ast.Call) -> str | None:
    for kw in call.keywords:
        if kw.arg == "prog":
            return _const_str(kw.value)
    return None


def _is_parser_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "ArgumentParser")
            or (isinstance(node.func, ast.Name) and node.func.id == "ArgumentParser")
        )
    )


def _command_from_if(test: ast.AST) -> str | None:
    for node in ast.walk(test):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            right = _const_str(node.comparators[0])
            if right and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", right):
                return right
    return None


def argparse_commands(path: Path) -> dict[str | None, set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parser_vars: dict[str, str | None] = {}
    flags_by_var: dict[str, set[str]] = {}

    def remember_parser(var: str, call: ast.Call, command: str | None) -> None:
        prog = _parser_prog(call) or ""
        if command is None and " " in prog:
            command = prog.split()[-1]
        parser_vars[var] = command
        flags_by_var.setdefault(var, set(IMPLICIT_FLAGS))

    def visit(node: ast.AST, command: str | None) -> None:
        if isinstance(node, ast.If):
            nested = _command_from_if(node.test) or command
            for child in node.body:
                visit(child, nested)
            for child in node.orelse:
                visit(child, command)
            return
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_id = node.targets[0].id
            if _is_parser_call(node.value):
                remember_parser(target_id, node.value, command)
            elif (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr in {"add_argument_group", "add_mutually_exclusive_group"}
                and isinstance(node.value.func.value, ast.Name)
            ):
                parent_cmd = parser_vars.get(node.value.func.value.id, command)
                parser_vars[target_id] = parent_cmd
                flags_by_var.setdefault(target_id, set(IMPLICIT_FLAGS))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            owner = node.func.value
            if isinstance(owner, ast.Name):
                flags_by_var.setdefault(owner.id, set(IMPLICIT_FLAGS))
                parser_vars.setdefault(owner.id, command)
                for arg in node.args:
                    value = _const_str(arg)
                    if value and value.startswith("-"):
                        flags_by_var[owner.id].add(value)
        for child in ast.iter_child_nodes(node):
            if isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                visit(child, command)
            elif not isinstance(node, ast.If):
                visit(child, command)

    visit(tree, None)

    commands: dict[str | None, set[str]] = {None: set(IMPLICIT_FLAGS)}
    for var, command in parser_vars.items():
        commands.setdefault(command, set(IMPLICIT_FLAGS)).update(flags_by_var.get(var, set()))
    if len(commands) == 1 and not parser_vars:
        # Scripts with add_argument on an untracked parser still get a union fallback.
        union = set(IMPLICIT_FLAGS)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                for arg in node.args:
                    value = _const_str(arg)
                    if value and value.startswith("-"):
                        union.add(value)
        commands[None] = union
    return commands


def script_index() -> tuple[dict[str, Path], dict[str, list[Path]]]:
    by_rel: dict[str, Path] = {}
    by_name: dict[str, list[Path]] = {}
    for path in (REPO / "scripts").rglob("*.py"):
        if _is_skipped(path):
            continue
        rel = path.relative_to(REPO).as_posix()
        by_rel[rel] = path
        by_name.setdefault(path.name, []).append(path)
    return by_rel, by_name


def resolve_script(cited: str, by_rel: dict[str, Path], by_name: dict[str, list[Path]]) -> Path | None:
    norm = cited.replace("\\", "/")
    if norm in by_rel:
        return by_rel[norm]
    if "/" not in norm:
        matches = by_name.get(norm, [])
        if len(matches) == 1:
            return matches[0]
    return None


def lens_from_rest(rest: str) -> str | None:
    for tok in rest.strip().split():
        cleaned = tok.strip("`\"'")
        if cleaned.startswith("-"):
            return None
        if cleaned:
            return cleaned.replace("-", "_")
    return None


def _span_tokens(rest: str) -> str:
    tokens: list[str] = []
    raw_tokens = [match.group(0) for match in TOKEN_RE.finditer(rest)]
    idx = 0
    while idx < len(raw_tokens):
        raw = raw_tokens[idx]
        idx += 1
        if raw.startswith("`") and set(raw) <= {"`"}:
            continue
        if "`" in raw:
            before = raw.split("`", 1)[0].strip()
            if before:
                tokens.append(before.strip(".,)"))
            break
        tok = raw
        if STOP_TOKEN_RE.search(tok) and not tok.startswith("("):
            break
        if tok.startswith("-"):
            tokens.append(tok.rstrip(").,;:"))
            continue
        if tok.endswith(".py") or tok.lower() in {"and", "or", "then"}:
            break
        if tok.startswith("("):
            group = tok
            while ")" not in group and idx < len(raw_tokens):
                group += " " + raw_tokens[idx]
                idx += 1
            extra = _parenthetical_span(group)
            if extra:
                tokens.extend(extra.split())
                continue
            break
        if not tokens:
            if re.fullmatch(r"[A-Za-z0-9_.<>=/-]+", tok):
                tokens.append(tok)
                continue
            break
        if tok[0] in "|,;:→)]}":
            break
        tokens.append(tok.strip(".,)"))
        if tok.endswith(")"):
            break
    return " ".join(tokens)


PAREN_SCRIPT_RE = re.compile(
    r"(?:^|[\s,;])(?:python(?:3)?(?:\.exe)?\s+)?"
    r"(?:[A-Za-z0-9_.-]+[/\\])*[A-Za-z0-9_.-]+\.py\b"
)


def _parenthetical_span(text: str) -> str:
    after = text.lstrip()
    if not after.startswith("("):
        return ""
    close = after.find(")")
    inner = after[1:close] if close >= 0 else after[1:]
    other = PAREN_SCRIPT_RE.search(inner)
    if other:
        inner = inner[: other.start()]
    known_commands = set(LENS_TO_SCRIPT) | {"ingest", "route", "build", "character"}
    command: str | None = None
    flags: list[str] = []
    identifiers_seen = 0
    saw_flag = False
    for raw in re.split(r"[\s,]+", inner.strip()):
        tok = raw.strip("`'\"().")
        if not tok:
            continue
        if tok.endswith(".py"):
            break
        found = FLAG_RE.findall(tok)
        if found:
            flags.extend(found)
            saw_flag = True
            continue
        if tok.lower() in {"and", "or", "then"}:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", tok):
            continue
        identifiers_seen += 1
        cleaned = tok.replace("-", "_")
        if (
            command is None
            and not saw_flag
            and identifiers_seen <= 2
            and cleaned in known_commands
        ):
            command = cleaned
    parts = ([command] if command else []) + flags
    return " ".join(parts)


def command_span(rest: str) -> str:
    lead = rest.lstrip()
    if lead.startswith("`"):
        return _parenthetical_span(lead[1:])
    spanned = _span_tokens(rest)
    close = rest.find("`")
    if close >= 0:
        extra = _parenthetical_span(rest[close + 1 :])
        if extra:
            spanned = f"{spanned} {extra}".strip()
    return spanned


def command_from_rest(rest: str, commands: dict[str | None, set[str]]) -> str | None:
    for tok in rest.strip().split():
        cleaned = tok.strip("`\"'")
        if not cleaned or cleaned.startswith("-"):
            return None
        if cleaned in commands:
            return cleaned
        return None
    return None


def check_paths(docs: list[Path]) -> list[str]:
    errors: list[str] = []
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        rel = doc.relative_to(REPO).as_posix()
        for match in STALE_PATH_RE.finditer(text):
            errors.append(
                f"{rel}: stale path `{match.group(0)}`. "
                "Fix: point the command at `scripts/<name>.py` in this repo."
            )
        for match in PATH_RE.finditer(text):
            cited = match.group(0).replace("\\", "/")
            if not (REPO / cited).exists():
                errors.append(
                    f"{rel}: documented path `{cited}` does not exist. "
                    "Fix: correct the path or restore the missing file."
                )
    return errors


def check_flags(docs: list[Path], by_rel: dict[str, Path], by_name: dict[str, list[Path]]) -> list[str]:
    errors: list[str] = []
    command_cache = {path: argparse_commands(path) for path in by_rel.values()}
    for doc in docs:
        text = unfold_continuations(doc.read_text(encoding="utf-8"))
        rel = doc.relative_to(REPO).as_posix()
        matches = list(INVOCATION_RE.finditer(text))
        for index, match in enumerate(matches):
            cited = match.group(1)
            line_end = text.find("\n", match.end())
            if line_end < 0:
                line_end = len(text)
            rest_end = line_end
            if index + 1 < len(matches) and matches[index + 1].start() < line_end:
                rest_end = matches[index + 1].start()
            rest = command_span(text[match.end() : rest_end])
            script_path = resolve_script(cited, by_rel, by_name)
            if script_path is None:
                continue
            flags = FLAG_RE.findall(rest)
            if not flags:
                continue
            prefixed = bool(re.search(r"(?:python(?:3)?(?:\.exe)?\s+|scripts[/\\])", match.group(0)))
            first = rest.split()[0] if rest.split() else ""
            if not prefixed and not first.startswith("-") and first not in LENS_TO_SCRIPT and first not in {
                "ingest",
                "route",
                "build",
                "character",
            }:
                continue
            script_name = script_path.name
            target_path = script_path
            commands = command_cache[script_path]
            if script_name == "data_optics.py":
                lens = lens_from_rest(rest)
                if lens in LENS_TO_SCRIPT:
                    target_name = LENS_TO_SCRIPT[lens]
                    target_path = by_name[target_name][0]
                    commands = command_cache[target_path]
                    script_name = target_name
                else:
                    continue
            elif script_name in SKIP_FLAG_SCRIPTS:
                continue
            command = command_from_rest(rest, commands)
            known = set(commands.get(command, set()))
            if command is None:
                known.update(commands.get(None, set()))
            # Default command may also accept flags defined only on the root parser.
            if command is not None:
                known.update(IMPLICIT_FLAGS)
            for flag in flags:
                if flag not in known:
                    where = f"{script_name} {command}" if command else script_name
                    errors.append(
                        f"{rel}: `{cited}` documents `{flag}`, but `{where}` does not accept it. "
                        f"Fix: change the documented command to a real flag on `{where}`, "
                        f"or add `{flag}` to that script's argparse."
                    )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    docs = iter_docs()
    by_rel, by_name = script_index()
    errors = check_paths(docs) + check_flags(docs, by_rel, by_name)
    if errors:
        print(f"ERROR: {len(errors)} documented CLI/path claim(s) do not match the repo.", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"agent CLI/path check OK ({len(docs)} files, {len(by_rel)} scripts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
