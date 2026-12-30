"""Workspace/chat/later Cordis verbs for the Klanker home chat.

The harness owns no workspace state here. It forwards each call to the
host command in ``AGENTS_WORKSPACE_CMD``: argv template + tool name + one
JSON arguments object. The command's stdout is exactly one JSON object.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

from .specialist_tool import _parse_dispatch_cmd

_TIMEOUT_SEC = 30


def _err(msg: str) -> str:
    print(json.dumps({"ok": False, "error": msg}), file=sys.stderr)
    return msg


def _clean_required(value: Any, key: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise SystemExit(_err(f"{key} must not be empty"))
    return text


def _dispatch(tool: str, payload: dict[str, Any]) -> int:
    template = os.environ.get("AGENTS_WORKSPACE_CMD", "").strip()
    if not template:
        raise SystemExit(_err("AGENTS_WORKSPACE_CMD is not set"))
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    argv = _parse_dispatch_cmd(template) + [tool, body]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=_TIMEOUT_SEC)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(_err(f"workspace cmd failed: {exc}"))
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()
        raise SystemExit(
            _err(f"workspace cmd exited {proc.returncode}" + (f": {detail}" if detail else ""))
        )
    stdout = (proc.stdout or "").strip()
    try:
        payload_out = json.loads(stdout)
    except ValueError:
        raise SystemExit(_err("workspace cmd stdout is not one JSON object"))
    if not isinstance(payload_out, dict):
        raise SystemExit(_err("workspace cmd stdout is not one JSON object"))
    print(stdout)
    return 0


def _add_given(payload: dict[str, Any], args: argparse.Namespace, *keys: str) -> None:
    for key in keys:
        text = str(getattr(args, key, "") or "").strip()
        if text:
            payload[key] = text


def cmd_list(args: argparse.Namespace) -> int:
    return _dispatch("workspace.list", {})


def cmd_create(args: argparse.Namespace) -> int:
    return _dispatch("workspace.create", {"name": _clean_required(args.name, "name")})


def cmd_start(args: argparse.Namespace) -> int:
    payload = {
        "workspace": _clean_required(args.workspace, "workspace"),
        "text": _clean_required(args.text, "text"),
    }
    _add_given(payload, args, "title", "then")
    return _dispatch("chat.start", payload)


def cmd_team(args: argparse.Namespace) -> int:
    payload = {
        "workspace": _clean_required(args.workspace, "workspace"),
        "text": _clean_required(args.text, "text"),
        "members": _clean_required(args.members, "members"),
    }
    _add_given(payload, args, "title", "then")
    return _dispatch("team.start", payload)


def cmd_continue(args: argparse.Namespace) -> int:
    payload = {
        "session": _clean_required(args.session, "session"),
        "text": _clean_required(args.text, "text"),
    }
    _add_given(payload, args, "workspace", "then")
    return _dispatch("chat.continue", payload)


def cmd_add(args: argparse.Namespace) -> int:
    return _dispatch(
        "later.add",
        {
            "workspace": _clean_required(args.workspace, "workspace"),
            "text": _clean_required(args.text, "text"),
        },
    )


def cmd_remove(args: argparse.Namespace) -> int:
    return _dispatch("later.remove", {"id": _clean_required(args.id, "id")})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner.workspace_tool")
    sub = parser.add_subparsers(dest="action")

    ls = sub.add_parser("list")
    ls.set_defaults(fn=cmd_list)

    create = sub.add_parser("create")
    create.add_argument("name")
    create.set_defaults(fn=cmd_create)

    start = sub.add_parser("start")
    start.add_argument("workspace")
    start.add_argument("text")
    start.add_argument("--title", default="")
    start.add_argument("--then", default="")
    start.set_defaults(fn=cmd_start)

    team = sub.add_parser("team")
    team.add_argument("workspace")
    team.add_argument("text")
    team.add_argument("members")
    team.add_argument("--title", default="")
    team.add_argument("--then", default="")
    team.set_defaults(fn=cmd_team)

    cont = sub.add_parser("continue")
    cont.add_argument("session")
    cont.add_argument("text")
    cont.add_argument("--workspace", default="")
    cont.add_argument("--then", default="")
    cont.set_defaults(fn=cmd_continue)

    add = sub.add_parser("add")
    add.add_argument("workspace")
    add.add_argument("text")
    add.set_defaults(fn=cmd_add)

    remove = sub.add_parser("remove")
    remove.add_argument("id")
    remove.set_defaults(fn=cmd_remove)

    args = parser.parse_args(argv)
    fn = getattr(args, "fn", None)
    if fn is None:
        parser.print_help()
        return 2
    return int(fn(args))


if __name__ == "__main__":
    sys.exit(main())
