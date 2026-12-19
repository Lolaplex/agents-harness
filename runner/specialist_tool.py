"""Specialist Cordis verbs: list, delegate, spawn.

``python -m runner.specialist_tool <verb>`` is the CLI the ``specialist.*``
module manifests invoke. A specialist is a workspace persona — upstream
contract: every workspace persona is a specialist background worker
(``role='specialist'``). ``delegate`` starts a detached background turn as
that persona and returns immediately; ``spawn`` writes a new specialist
persona manifest into the workspace.

Privacy invariant (fail closed): in a shared workspace
(``ws.is_shared()`` — multi-member, ``sync_policy == 'shared'``, or an
unreadable member registry) the spawned specialist child receives ONLY the
explicit task brief plus workspace-scoped context:

- ``runner.delegate`` strips ``AGENTS_USER``/``AGENTS_USER_DIR`` from the
  child env, so no User-Plane private memory/rules/skills can resolve.
- the child turn runs with ``AGENTS_ROOM_MODE=1``, reusing the shared-room
  gate: host-local profile, aliases, timezone and private recall providers
  stay out of the prompt and ``mcp.memory*`` modules leave the catalog.

Guardrails mirror persona messaging: the sender identity is never an
argument, and delegate depth limits apply unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

from . import delegate
from .personas import list_personas, load_persona

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _err(msg: str) -> str:
    print(json.dumps({"ok": False, "error": msg}), file=sys.stderr)
    return msg


def _out(payload: Any) -> int:
    print(json.dumps(payload, ensure_ascii=False, default=str))
    return 0


def _ws(workspace_id: str = ""):
    """Resolve the target workspace: explicit id, else the env workspace."""
    from agents_workspace import Workspace

    clean = (workspace_id or "").strip()
    if not clean:
        return Workspace.from_env()
    return delegate._resolve_workspace_id(clean)


def _is_shared(ws) -> bool:
    """Fail closed: an unreadable member registry counts as shared."""
    if ws is None or not callable(getattr(ws, "is_shared", None)):
        return True
    try:
        return bool(ws.is_shared())
    except Exception:
        return True


def _specialist_rows(ws) -> list[dict[str, Any]]:
    rows = []
    for row in list_personas(ws):
        role = str(row.get("role") or "").strip()
        # Upstream contract: every workspace persona is a specialist; a
        # missing role predates the marker and still counts.
        if role not in ("", "specialist"):
            continue
        rows.append(
            {
                "id": row.get("id"),
                "name": row.get("name") or row.get("id"),
                "role": role or "specialist",
                "role_description": row.get("role_description") or "",
                "accepts_messages": row.get("accepts_messages", True),
                "source": row.get("source") or "",
            }
        )
    return rows


def cmd_list(args: argparse.Namespace) -> int:
    ws = _ws(getattr(args, "workspace_id", ""))
    rows = _specialist_rows(ws)
    out: dict[str, Any] = {"ok": True, "workspace": str(ws.id or ""), "specialists": rows}
    if getattr(args, "all", False):
        specialist_ids = {str(r.get("id") or "") for r in rows}
        out["other_personas"] = [
            {
                "id": row.get("id"),
                "name": row.get("name") or row.get("id"),
                "role": str(row.get("role") or ""),
                "source": row.get("source") or "",
            }
            for row in list_personas(ws)
            if str(row.get("id") or "") not in specialist_ids
        ]
    return _out(out)


def _parse_dispatch_cmd(template: str) -> list[str]:
    """Split ``AGENTS_SPECIALIST_DISPATCH_CMD`` like runner/session_gate does.

    The value is an argv template, never a shell string: ``shlex.split``
    with ``posix`` off on Windows, where a matching pair of quote chars is
    stripped so a quoted path runs as the path, not a string literal.
    """
    try:
        tokens = shlex.split(template, posix=(os.name != "nt"))
    except ValueError as exc:
        raise SystemExit(_err(f"dispatch cmd parse failed: {exc}"))
    if os.name == "nt":
        tokens = [
            t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t
            for t in tokens
        ]
    if not tokens:
        raise SystemExit(_err("dispatch cmd parsed to an empty argv"))
    return tokens


def _dispatch_external(template: str, specialist: str, brief: str, workspace_id: str) -> int:
    """Replacement dispatcher contract: run the configured command with
    ``argv + [specialist, brief]`` (plus ``--workspace-id`` when set) and
    proxy its stdout JSON object as the tool result.

    Fails loud — nonzero exit, timeout, or stdout that is not exactly one
    JSON object is an error. There is no fallback and no dual-dispatch:
    when the seam is configured it owns the dispatch.
    """
    argv = _parse_dispatch_cmd(template) + [specialist, brief]
    if workspace_id:
        argv += ["--workspace-id", workspace_id]
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(_err(f"dispatch cmd failed: {exc}"))
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()
        raise SystemExit(
            _err(
                f"dispatch cmd exited {proc.returncode}"
                + (f": {detail}" if detail else "")
            )
        )
    stdout = (proc.stdout or "").strip()
    try:
        payload = json.loads(stdout)
    except ValueError:
        raise SystemExit(_err("dispatch cmd stdout is not one JSON object"))
    if not isinstance(payload, dict):
        raise SystemExit(_err("dispatch cmd stdout is not one JSON object"))
    print(stdout)
    return 0


def cmd_delegate(args: argparse.Namespace) -> int:
    mode = (args.mode or "background").strip().lower()
    if mode != "background":
        raise SystemExit(_err(f"unsupported mode {mode!r}: only 'background' is implemented"))
    brief = str(args.task_brief or "").strip()
    if not brief:
        raise SystemExit(_err("delegate requires a non-empty task_brief"))
    specialist = str(args.specialist or "").strip()
    try:
        ws = _ws(args.workspace_id)
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    row = load_persona(specialist, ws)
    if row is None:
        raise SystemExit(_err(f"unknown specialist: {specialist!r}"))
    role = str(row.get("role") or "").strip()
    if role not in ("", "specialist"):
        raise SystemExit(_err(f"persona {specialist!r} is not a specialist (role={role!r})"))
    workspace_id = (args.workspace_id or "").strip()
    dispatch_cmd = os.environ.get("AGENTS_SPECIALIST_DISPATCH_CMD", "").strip()
    if dispatch_cmd:
        return _dispatch_external(dispatch_cmd, specialist, brief, workspace_id)
    extra_env: dict[str, str] = {}
    shared = _is_shared(ws)
    if shared:
        # Reuse the shared-room privacy gate in the child turn: no host-local
        # profile/aliases/timezone, no private recall providers, no mcp.memory*
        # modules in the catalog. runner.delegate additionally strips the
        # user-plane env keys for shared workspaces.
        extra_env["AGENTS_ROOM_MODE"] = "1"
    try:
        spawned = delegate.spawn(
            brief,
            persona=str(row.get("id") or specialist),
            workspace_id=(args.workspace_id or "").strip(),
            extra_env=extra_env,
        )
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    return _out(
        {
            "ok": True,
            "mode": "background",
            "specialist": str(row.get("id") or specialist),
            "workspace": str(ws.id or ""),
            "delegate": spawned["id"],
            "session": spawned.get("session") or "",
            "state": spawned.get("state") or "running",
            "shared_workspace": shared,
        }
    )


def cmd_spawn(args: argparse.Namespace) -> int:
    slug = str(args.slug or "").strip().lower()
    if not _SLUG_RE.match(slug):
        raise SystemExit(_err(f"invalid specialist slug: {slug!r}"))
    role_prompt = str(args.role_prompt or "").strip()
    if not role_prompt:
        raise SystemExit(_err("spawn requires a non-empty role_prompt"))
    try:
        ws = _ws(args.workspace_id)
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    existing = load_persona(slug, ws)
    if existing is not None and str(existing.get("source") or "") == "package":
        raise SystemExit(_err(f"slug {slug!r} collides with a package persona"))
    persona_dir = ws.personas / slug
    try:
        persona_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "id": slug,
            "name": slug,
            "role": "specialist",
            "accepts_messages": True,
            "system_append": role_prompt,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (persona_dir / "persona.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        raise SystemExit(_err(f"cannot write specialist manifest: {exc}"))
    return _out(
        {
            "ok": True,
            "specialist": slug,
            "workspace": str(ws.id or ""),
            "persona_dir": str(persona_dir),
            "created": existing is None,
        }
    )


_HELP_JSON = {
    "name": "specialist",
    "description": "Specialist discovery, background delegation and spawning.",
    "commands": {
        "list": {
            "usage": "list [--workspace-id WS] [--all]",
            "side_effects": "read-only",
            "parameters": {
                "type": "object",
                "properties": {
                    "workspace_id": {"type": "string"},
                    "all": {"type": "boolean"},
                },
            },
        },
        "delegate": {
            "usage": "delegate SPECIALIST TASK_BRIEF [--workspace-id WS] [--mode background]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "specialist": {"type": "string"},
                    "task_brief": {"type": "string"},
                    "workspace_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["background"]},
                },
                "required": ["specialist", "task_brief"],
            },
        },
        "spawn": {
            "usage": "spawn SLUG ROLE_PROMPT [--workspace-id WS]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "role_prompt": {"type": "string"},
                    "workspace_id": {"type": "string"},
                },
                "required": ["slug", "role_prompt"],
            },
        },
    },
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner.specialist_tool")
    parser.add_argument("--help-json", action="store_true")
    sub = parser.add_subparsers(dest="action")

    ls = sub.add_parser("list")
    ls.add_argument("--workspace-id", dest="workspace_id", default="")
    ls.add_argument("--all", action="store_true")
    ls.set_defaults(fn=cmd_list)

    dl = sub.add_parser("delegate")
    dl.add_argument("specialist")
    dl.add_argument("task_brief")
    dl.add_argument("--workspace-id", dest="workspace_id", default="")
    dl.add_argument("--mode", default="background")
    dl.set_defaults(fn=cmd_delegate)

    sp = sub.add_parser("spawn")
    sp.add_argument("slug")
    sp.add_argument("role_prompt")
    sp.add_argument("--workspace-id", dest="workspace_id", default="")
    sp.set_defaults(fn=cmd_spawn)

    args = parser.parse_args(argv)
    if args.help_json:
        return _out(_HELP_JSON)
    fn = getattr(args, "fn", None)
    if fn is None:
        parser.print_help()
        return 2
    try:
        return fn(args)
    except (ValueError, KeyError) as exc:
        raise SystemExit(_err(str(exc)))


if __name__ == "__main__":
    sys.exit(main())
