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
from pathlib import Path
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


def _first_nonempty_line(text: Any) -> str:
    for line in str(text or "").splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def _summary(system_append: Any = "", role_description: Any = "") -> str:
    return (_first_nonempty_line(system_append) or _first_nonempty_line(role_description))[:160]


def _workspace_manifest(ws, persona_id: Any) -> dict[str, Any]:
    """Raw workspace manifest, including fields list_personas allowlists away."""
    pid = str(persona_id or "").strip()
    if not pid or "/" in pid or "\\" in pid or ".." in pid:
        return {}
    try:
        path = Path(ws.personas) / pid / "persona.json"
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return {}
    return data if isinstance(data, dict) else {}


def _specialist_rows(ws) -> list[dict[str, Any]]:
    rows = []
    for row in list_personas(ws):
        role = str(row.get("role") or "").strip()
        # Upstream contract: every workspace persona is a specialist; a
        # missing role predates the marker and still counts.
        if role not in ("", "specialist"):
            continue
        raw = _workspace_manifest(ws, row.get("id")) if row.get("source") == "workspace" else {}
        if raw.get("team"):
            continue  # a team is started as a chat, not as a helper
        system_append = row.get("system_append")
        if system_append in (None, ""):
            system_append = raw.get("system_append")
        role_description = row.get("role_description")
        if role_description in (None, ""):
            role_description = raw.get("role_description")
        provider = row.get("provider", raw.get("provider", ""))
        model = row.get("model", raw.get("model", ""))
        rows.append(
            {
                "id": row.get("id"),
                "name": row.get("name") or row.get("id"),
                "role": role or "specialist",
                "role_description": str(role_description or ""),
                "summary": _summary(system_append, role_description),
                "provider": str(provider or ""),
                "model": str(model or ""),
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


def _dispatch_external(
    template: str,
    specialist: str,
    brief: str,
    workspace_id: str,
    *,
    mission_id: str = "",
    title: str = "",
    provider: str = "",
    model: str = "",
    reasoning: str = "",
    continue_task: str = "",
) -> int:
    """Replacement dispatcher contract: run the configured command with
    ``argv + [specialist, brief]`` (plus optional mission/job metadata and
    ``--workspace-id`` when set) and proxy its stdout JSON object as the
    tool result.

    Fails loud — nonzero exit, timeout, or stdout that is not exactly one
    JSON object is an error. There is no fallback and no dual-dispatch:
    when the seam is configured it owns the dispatch.
    """
    argv = _parse_dispatch_cmd(template) + [specialist, brief]
    if mission_id:
        argv += ["--mission-id", mission_id]
    if title:
        argv += ["--title", title]
    if provider:
        argv += ["--provider", provider]
    if model:
        argv += ["--model", model]
    if reasoning:
        argv += ["--reasoning", reasoning]
    if continue_task:
        argv += ["--continue-task", continue_task]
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
    if _workspace_manifest(ws, row.get("id")).get("team"):
        raise SystemExit(_err(f"{specialist!r} is a team; the person starts it in the app"))
    workspace_id = (args.workspace_id or "").strip()
    mission_id = str(getattr(args, "mission_id", "") or "").strip()
    title = str(getattr(args, "title", "") or "").strip()
    provider = str(getattr(args, "provider", "") or "").strip()
    model = str(getattr(args, "model", "") or "").strip()
    reasoning = str(getattr(args, "reasoning", "") or "").strip().lower()
    continue_task = str(getattr(args, "continue_task", "") or "").strip()
    if mission_id:
        try:
            from .mission_tool import require_mission

            require_mission(mission_id, workspace_id=workspace_id)
        except Exception as exc:
            raise SystemExit(_err(str(exc)))
    dispatch_cmd = os.environ.get("AGENTS_SPECIALIST_DISPATCH_CMD", "").strip()
    if dispatch_cmd:
        return _dispatch_external(
            dispatch_cmd,
            specialist,
            brief,
            workspace_id,
            mission_id=mission_id,
            title=title,
            provider=provider,
            model=model,
            reasoning=reasoning,
            continue_task=continue_task,
        )
    if continue_task:
        raise SystemExit(_err("--continue-task needs the klanker dispatcher"))
    extra_env: dict[str, str] = {"AGENTS_ORCHESTRATOR_MODE": "0"}
    if mission_id:
        extra_env["AGENTS_MISSION_ID"] = mission_id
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
            provider=provider,
            model=model,
            persona=str(row.get("id") or specialist),
            workspace_id=(args.workspace_id or "").strip(),
            extra_env=extra_env,
            mission_id=mission_id,
            title=title,
            reasoning=reasoning,
        )
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    if mission_id:
        try:
            from .mission_tool import assign_specialist_to_mission

            assign_specialist_to_mission(
                mission_id,
                str(row.get("id") or specialist),
                workspace_id=workspace_id,
            )
        except Exception as exc:
            delegate.cancel(spawned["id"])
            raise SystemExit(_err(str(exc)))
    return _out(
        {
            "ok": True,
            "mode": "background",
            "specialist": str(row.get("id") or specialist),
            "workspace": str(ws.id or ""),
            "delegate": spawned["id"],
            "job": spawned["id"],
            "session": spawned.get("session") or "",
            "state": spawned.get("state") or "running",
            "shared_workspace": shared,
            "mission_id": mission_id,
            "title": title,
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
    if existing is not None:
        existing_role = str(existing.get("role") or "").strip()
        if existing_role not in ("", "specialist"):
            raise SystemExit(_err(f"slug {slug!r} collides with a non-specialist persona"))
        return _out(
            {
                "ok": True,
                "specialist": slug,
                "created": False,
                "reused": True,
                "workspace": str(ws.id or ""),
                "persona_dir": str(persona_dir),
                "summary": _summary(
                    existing.get("system_append")
                    or _workspace_manifest(ws, slug).get("system_append"),
                    existing.get("role_description")
                    or _workspace_manifest(ws, slug).get("role_description"),
                ),
                "note": "this specialist already exists; use it, or change it with specialist.configure",
            }
        )
    provider = str(getattr(args, "provider", "") or "").strip()
    model = str(getattr(args, "model", "") or "").strip()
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
        if provider:
            manifest["provider"] = provider
        if model:
            manifest["model"] = model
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
            "created": True,
            "reused": False,
        }
    )


def cmd_configure(args: argparse.Namespace) -> int:
    slug = str(args.slug or "").strip().lower()
    if not _SLUG_RE.match(slug):
        raise SystemExit(_err(f"invalid specialist slug: {slug!r}"))
    try:
        ws = _ws(args.workspace_id)
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    existing = load_persona(slug, ws)
    if existing is None:
        raise SystemExit(_err(f"unknown specialist: {slug!r}"))
    if str(existing.get("source") or "") == "package":
        raise SystemExit(_err(f"cannot configure package persona {slug!r} in place"))
    role = str(existing.get("role") or "").strip()
    if role not in ("", "specialist"):
        raise SystemExit(_err(f"persona {slug!r} is not a specialist (role={role!r})"))
    path = ws.personas / slug / "persona.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("persona manifest is not an object")
    except (OSError, ValueError) as exc:
        raise SystemExit(_err(f"cannot read specialist manifest: {exc}"))
    changed: list[str] = []
    role_prompt = args.role_prompt
    if role_prompt is not None:
        role_prompt = str(role_prompt).strip()
        if not role_prompt:
            raise SystemExit(_err("configure requires a non-empty role_prompt when provided"))
        data["system_append"] = role_prompt
        changed.append("role_prompt")
    name = str(getattr(args, "name", "") or "").strip()
    if name:
        data["name"] = name
        changed.append("name")
    if getattr(args, "accepts_messages", False):
        data["accepts_messages"] = True
        changed.append("accepts_messages")
    for key in ("provider", "model"):
        value = getattr(args, key, None)
        if value is None:
            continue
        value = str(value).strip()
        if value == "inherit":
            data.pop(key, None)
            changed.append(key)
        elif value:
            data[key] = value
            changed.append(key)
    if not changed:
        raise SystemExit(_err("configure needs role_prompt, name, accepts_messages, provider, or model"))
    try:
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as exc:
        raise SystemExit(_err(f"cannot write specialist manifest: {exc}"))
    return _out(
        {
            "ok": True,
            "specialist": slug,
            "workspace": str(ws.id or ""),
            "configured": changed,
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
            "usage": "delegate SPECIALIST TASK_BRIEF [--workspace-id WS] [--mode background] [--mission-id ID] [--title TITLE] [--provider NAME] [--model ID] [--reasoning LEVEL] [--continue-task TASK_ID]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "specialist": {"type": "string"},
                    "task_brief": {"type": "string"},
                    "workspace_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["background"]},
                    "mission_id": {"type": "string"},
                    "title": {"type": "string"},
                    "provider": {"type": "string", "description": "Provider for this job. Leave out to inherit."},
                    "model": {"type": "string", "description": "Model for this job. Pick the cheapest that can do it. Leave out to inherit."},
                    "reasoning": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "xhigh", "max"],
                        "description": "Thinking effort for this job. Leave out to inherit.",
                    },
                    "continue_task": {
                        "type": "string",
                        "description": "Task id of an earlier job of this specialist. It continues with its memory; task_brief is the next instruction.",
                    },
                },
                "required": ["specialist", "task_brief"],
            },
        },
        "spawn": {
            "usage": "spawn SLUG ROLE_PROMPT [--provider NAME] [--model ID] [--workspace-id WS]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "role_prompt": {"type": "string"},
                    "provider": {"type": "string", "description": "Provider for this job. Leave out to inherit."},
                    "model": {"type": "string", "description": "Model for this job. Pick the cheapest that can do it. Leave out to inherit."},
                    "workspace_id": {"type": "string"},
                },
                "required": ["slug", "role_prompt"],
            },
        },
        "configure": {
            "usage": "configure SLUG [--role-prompt TEXT] [--name NAME] [--accepts-messages] [--provider NAME] [--model ID] [--workspace-id WS]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "role_prompt": {"type": "string"},
                    "name": {"type": "string"},
                    "accepts_messages": {"type": "boolean"},
                    "provider": {"type": "string", "description": "Provider for this job. Leave out to inherit."},
                    "model": {"type": "string", "description": "Model for this job. Pick the cheapest that can do it. Leave out to inherit."},
                    "workspace_id": {"type": "string"},
                },
                "required": ["slug"],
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
    dl.add_argument("--mission-id", dest="mission_id", default="")
    dl.add_argument("--title", default="")
    dl.add_argument("--provider", default="")
    dl.add_argument("--model", default="")
    dl.add_argument("--reasoning", default="", choices=["", "low", "medium", "high", "xhigh", "max"])
    dl.add_argument("--continue-task", dest="continue_task", default="")
    dl.set_defaults(fn=cmd_delegate)

    sp = sub.add_parser("spawn")
    sp.add_argument("slug")
    sp.add_argument("role_prompt")
    sp.add_argument("--provider", default="")
    sp.add_argument("--model", default="")
    sp.add_argument("--workspace-id", dest="workspace_id", default="")
    sp.set_defaults(fn=cmd_spawn)

    cf = sub.add_parser("configure")
    cf.add_argument("slug")
    cf.add_argument("--role-prompt", dest="role_prompt", default=None)
    cf.add_argument("--name", default="")
    cf.add_argument("--accepts-messages", action="store_true")
    cf.add_argument("--provider", default=None)
    cf.add_argument("--model", default=None)
    cf.add_argument("--workspace-id", dest="workspace_id", default="")
    cf.set_defaults(fn=cmd_configure)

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
