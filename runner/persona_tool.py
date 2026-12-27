"""Persona messaging Cordis verbs: list, inbox, send, ask, handoff, reply.

``python -m runner.persona_tool <verb>`` is the CLI the ``persona.*`` module
manifests invoke. It rides the ``agents_workspace.inbox`` message schema
(thread_id, hop/max_hops, mode ask|handoff, peer policy) and, when the host
has the signed store lane, canonical A2A envelopes — the executor only sees
exit codes.

Guardrails:
- ``from_persona`` is ``AGENTS_PERSONA`` from the environment, never an arg a
  model can spoof.
- ``AGENTS_PERSONA_HOP`` counts messaging depth; ``ask``/``handoff`` refuse at
  ``AGENTS_PERSONA_MAX_HOPS`` (default 3). A spawned consult turn inherits
  ``hop + 1``.
- Direct self-messages are refused unless ``AGENTS_PERSONA_SELF=1``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import uuid
from typing import Any

from . import delegate
from .personas import list_personas

# runner.loop prints reply text, then this marker, then the session trailer —
# never let the machine block leak into inbox replies (klanker/routine.py
# strips the same marker for the same reason).
_LOOP_TRAILER = "---agents-loop-trailer---"


def _ws():
    from agents_workspace import Workspace

    return Workspace.from_env()


def _sender() -> str:
    return os.environ.get("AGENTS_PERSONA", "").strip()


def _hop() -> int:
    try:
        return int(os.environ.get("AGENTS_PERSONA_HOP", "0") or 0)
    except ValueError:
        return 0


def _max_hops() -> int:
    try:
        return int(os.environ.get("AGENTS_PERSONA_MAX_HOPS", "3") or 3)
    except ValueError:
        return 3


def _hop_guard() -> None:
    if _hop() >= _max_hops():
        raise SystemExit(_err(f"persona hop limit reached ({_hop()}/{_max_hops()})"))


def _self_guard(to: str) -> None:
    if to == _sender() and os.environ.get("AGENTS_PERSONA_SELF", "") != "1":
        raise SystemExit(_err(f"self-message refused (to={to!r} = AGENTS_PERSONA)"))


def _err(msg: str) -> str:
    print(json.dumps({"ok": False, "error": msg}), file=sys.stderr)
    return msg


def _out(payload: Any) -> int:
    print(json.dumps(payload, ensure_ascii=False, default=str))
    return 0


def _persona_rows(ws) -> list[dict[str, Any]]:
    rows = []
    for row in list_personas(ws):
        meta = {}
        try:
            from agents_workspace.inbox import persona_meta

            meta = persona_meta(ws, str(row.get("id") or ""))
        except Exception:
            pass
        rows.append(
            {
                "id": row.get("id"),
                "name": row.get("name") or row.get("id"),
                "role": meta.get("role") or row.get("role") or "",
                "accepts_messages": meta.get("accepts_messages", True),
                "source": row.get("source") or "",
            }
        )
    return rows


def cmd_list(_args: argparse.Namespace) -> int:
    return _out({"ok": True, "personas": _persona_rows(_ws())})


def _a2a_support() -> dict[str, Any] | None:
    try:
        from agents_store.db import connect
        from agents_wire.a2a import sign_a2a_message
        from klanker.a2a_store import append_a2a_message, project_a2a_threads
        from klanker.oplog_auth import device_secret_bytes
    except ImportError:
        return None

    def all_messages(conn) -> list[dict[str, Any]]:
        return [
            message
            for thread in project_a2a_threads(conn)
            for message in thread.get("messages", [])
        ]

    return {
        "connect": connect,
        "sign": sign_a2a_message,
        "append": append_a2a_message,
        "messages": all_messages,
        "device_secret": device_secret_bytes,
    }


def _open_a2a_lane(ws) -> dict[str, Any] | None:
    support = _a2a_support()
    if support is None or not ws.store_db.is_file():
        return None
    secret, did = support["device_secret"]()
    if not secret or not did:
        return None
    conn = support["connect"](ws.store_db, check_same_thread=False)
    return dict(support, conn=conn, secret=secret, did=did)


def _pending_a2a_messages(ws, persona: str) -> list[dict[str, Any]]:
    if not ws.store_db.is_file():
        return []
    try:
        from klanker.a2a_dispatch import list_pending_a2a
    except ImportError:
        return []
    conn = sqlite3.connect(ws.store_db.as_uri() + "?mode=ro", uri=True)
    try:
        return list_pending_a2a(conn, target_personas={persona})
    finally:
        conn.close()


def cmd_inbox(args: argparse.Namespace) -> int:
    from agents_workspace.inbox import list_inbox

    ws = _ws()
    persona = (args.persona or args.persona_flag or "").strip() or _sender()
    if not persona:
        raise SystemExit(_err("inbox needs a persona id (arg or AGENTS_PERSONA)"))
    tasks = list_inbox(ws, persona)
    if args.status:
        tasks = [t for t in tasks if t.get("status") == args.status]
    out = {"ok": True, "persona": persona, "tasks": tasks}
    a2a_messages = _pending_a2a_messages(ws, persona)
    if a2a_messages:
        out["a2a_messages"] = a2a_messages
    return _out(out)


def _spawn_persona_turn(to: str, prompt: str, task_id: str, thread_id: str) -> str:
    """Delegate turn as persona ``to``; hop counter propagates via env."""
    os.environ["AGENTS_PERSONA_HOP"] = str(_hop() + 1)
    brief = (
        f"[persona inbox task {task_id} thread {thread_id} "
        f"from {_sender() or 'system'}] {prompt}"
    )
    spawned = delegate.spawn(brief, persona=to)
    return str(spawned["id"])


def _bind_before_spawn() -> None:
    """Bind the forwarded parent session BEFORE any inbox mutation —
    a bind that fails after ``create_task`` would orphan the task."""
    try:
        delegate.bind_parent_session()
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))


def _message_subject(body: str) -> str:
    first = str(body or "").strip().splitlines()[0] if str(body or "").strip() else ""
    return (first or "persona message")[:80]


def _a2a_send(args: argparse.Namespace, ws) -> dict[str, Any] | None:
    lane = _open_a2a_lane(ws)
    if lane is None:
        return None
    conn = lane["conn"]
    try:
        sender_persona = _sender()
        if not sender_persona:
            raise ValueError("send needs AGENTS_PERSONA")
        from agents_workspace.inbox import _check_peer

        if sender_persona != args.to:
            _check_peer(ws, sender_persona, args.to)
        host_id = ws.host.host_id()
        ws_id = str(ws.id or "")
        sender_hop = f"{sender_persona}@{ws_id}"
        parent = None
        if args.parent:
            parent = next(
                (
                    env
                    for env in lane["messages"](conn)
                    if str(env.get("message_id") or "") == args.parent
                ),
                None,
            )
            if parent is None:
                raise ValueError(f"missing_parent: {args.parent}")

        target_endpoint = {
            "did": None,
            "host_id": host_id,
            "ws_id": ws_id,
            "persona": args.to,
        }
        wire_kind = "request"
        if parent is not None:
            conversation_id = str(parent.get("conversation_id") or "")
            if args.conversation and args.conversation != conversation_id:
                raise ValueError(
                    f"conversation mismatch: parent is {conversation_id!r}, got {args.conversation!r}"
                )
            root_task_id = str(parent.get("root_task_id") or "")
            parent_lineage = [str(hop) for hop in (parent.get("lineage") or [])]
            lineage = list(parent_lineage)
            if not lineage or lineage[-1] != sender_hop:
                lineage.append(sender_hop)
            hop_count = int(parent.get("hop_count") or 0) + 1
            parent_budget = parent.get("budget") or {}
            budget = {
                "max_messages": int(parent_budget.get("max_messages") or 32),
                "max_fanout": int(parent_budget.get("max_fanout") or 4),
            }
            max_hops = int(parent.get("max_hops") or _max_hops())
            for endpoint in (parent.get("from"), parent.get("to")):
                if isinstance(endpoint, dict) and str(endpoint.get("persona") or "") == args.to:
                    target_endpoint = dict(endpoint)
                    break
            target_ws = str(target_endpoint.get("ws_id") or ws_id)
            target_hop = f"{args.to}@{target_ws}"
            if sender_hop in parent_lineage or target_hop in parent_lineage:
                wire_kind = "reply"
        else:
            conversation_id = args.conversation or f"conv_{uuid.uuid4().hex}"
            root_task_id = f"root_{uuid.uuid4().hex}"
            lineage = [sender_hop]
            hop_count = _hop()
            budget = {"max_messages": 32, "max_fanout": 4}
            max_hops = _max_hops()

        message_id = f"msg_{uuid.uuid4().hex}"
        idem_basis = {
            "conversation_id": conversation_id,
            "parent_message_id": args.parent or "",
            "from": sender_persona,
            "to": args.to,
            "kind": args.kind,
            "body": args.body,
        }
        idempotency_key = "idem_" + hashlib.sha256(
            json.dumps(idem_basis, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        envelope = lane["sign"](
            lane["secret"],
            message_id=message_id,
            conversation_id=conversation_id,
            root_task_id=root_task_id,
            kind=wire_kind,
            to=target_endpoint,
            sender={
                "host_id": host_id,
                "ws_id": ws_id,
                "persona": sender_persona,
            },
            lineage=lineage,
            hop_count=hop_count,
            max_hops=max_hops,
            budget=budget,
            idempotency_key=idempotency_key,
            parent_message_id=args.parent or None,
            payload={
                "subject": _message_subject(args.body),
                "text": args.body,
                "metadata": {"persona_kind": args.kind},
            },
        )
        appended = lane["append"](
            conn,
            envelope,
            trusted_signers={str((envelope.get("auth") or {}).get("signer") or lane["did"])},
            actor="persona-send",
        )
        return {
            "ok": True,
            "transport": "a2a_store",
            "message_id": str(appended.get("message_id") or message_id),
            "conversation_id": conversation_id,
            "to": args.to,
            "from": sender_persona,
            "hop": _hop(),
        }
    finally:
        conn.close()


def cmd_send(args: argparse.Namespace) -> int:
    args.to = str(args.to or "").strip()
    _hop_guard()
    _self_guard(args.to)
    ws = _ws()
    try:
        a2a_result = _a2a_send(args, ws)
    except Exception as exc:
        raise SystemExit(_err(f"a2a send failed: {exc}"))
    if a2a_result is not None:
        return _out(a2a_result)

    from agents_workspace.inbox import create_task

    task = create_task(
        ws,
        args.to,
        args.body,
        from_persona=_sender(),
        to_persona=args.to,
        thread_id=args.conversation or "",
        mode="handoff",
        hop=_hop(),
        max_hops=_max_hops(),
    )
    return _out(
        {
            "ok": True,
            "transport": "workspace_inbox",
            "task_id": task["id"],
            "thread_id": task["thread_id"],
            "to": args.to,
            "from": _sender(),
            "hop": _hop(),
        }
    )


def cmd_ask(args: argparse.Namespace) -> int:
    _hop_guard()
    _self_guard(args.to)
    ws = _ws()
    _bind_before_spawn()
    from agents_workspace.inbox import create_task, reply_task

    job_task_id = os.environ.get("AGENTS_JOB_TASK_ID", "").strip()
    asks_file = None
    if job_task_id:
        import re
        from datetime import datetime, timezone

        try:
            max_asks = int(os.environ.get("AGENTS_JOB_MAX_ASKS") or "3")
        except ValueError:
            raise SystemExit(_err("AGENTS_JOB_MAX_ASKS must be an integer"))
        safe_task_id = re.sub(r"[^A-Za-z0-9_.-]", "_", job_task_id)
        asks_file = ws.dir / "run" / "asks" / safe_task_id
        try:
            used = (
                len(asks_file.read_text(encoding="utf-8").splitlines())
                if asks_file.is_file()
                else 0
            )
        except OSError as exc:
            raise SystemExit(_err(f"cannot count job asks: {exc}"))
        if used >= max_asks:
            raise SystemExit(
                _err(f"this job has used its {max_asks} questions; "
                     "finish with what you know or report what is missing")
            )
    task = create_task(
        ws,
        args.to,
        args.prompt,
        from_persona=_sender(),
        to_persona=args.to,
        mode="ask",
        hop=_hop(),
        max_hops=_max_hops(),
    )
    if asks_file is not None:
        try:
            asks_file.parent.mkdir(parents=True, exist_ok=True)
            with asks_file.open("a", encoding="utf-8") as fh:
                fh.write(datetime.now(timezone.utc).isoformat() + "\n")
        except OSError as exc:
            raise SystemExit(_err(f"cannot count job asks: {exc}"))
        os.environ["AGENTS_PERSONA_MAX_HOPS"] = "1"
    dlg_id = _spawn_persona_turn(args.to, args.prompt, task["id"], task["thread_id"])
    state = delegate.result(dlg_id, timeout_sec=args.timeout, tail=50)
    reply = (state.get("stdout") or "").split(_LOOP_TRAILER, 1)[0].strip()
    if state.get("timed_out") or state.get("state") != "exited" or state.get("exit_code") != 0:
        reply_task(ws, task["id"], status="failed", result=reply or "no reply")
        return _out(
            {
                "ok": False,
                "thread_id": task["thread_id"],
                "task_id": task["id"],
                "delegate": dlg_id,
                "state": state.get("state"),
                "exit_code": state.get("exit_code"),
                "error": "persona turn failed or timed out",
            }
        )
    reply_task(ws, task["id"], result=reply, reply_summary=reply[:200], status="done")
    return _out(
        {
            "ok": True,
            "thread_id": task["thread_id"],
            "task_id": task["id"],
            "delegate": dlg_id,
            "reply": reply,
        }
    )


def cmd_handoff(args: argparse.Namespace) -> int:
    args.to = args.to or args.to_flag
    if not str(args.to or "").strip():
        raise SystemExit(_err("handoff needs a target persona"))
    _hop_guard()
    if args.wake:
        _bind_before_spawn()
    from agents_workspace.inbox import create_task, handoff

    ws = _ws()
    if args.task_id:
        task = handoff(ws, args.task_id, args.to, note=args.note or "")
    else:
        if not args.title:
            raise SystemExit(_err("handoff needs --task-id or --title"))
        _self_guard(args.to)
        task = create_task(
            ws,
            args.to,
            args.title,
            note=args.note or "",
            from_persona=_sender(),
            to_persona=args.to,
            mode="handoff",
            hop=_hop(),
            max_hops=_max_hops(),
        )
    out = {
        "ok": True,
        "task_id": task["id"],
        "thread_id": task.get("thread_id"),
        "owner": task.get("owner"),
        "hop": task.get("hop"),
    }
    if args.wake:
        dlg = _spawn_persona_turn(
            args.to, args.title or args.note or f"inbox task {task['id']}",
            task["id"], str(task.get("thread_id") or ""),
        )
        out["wake_delegate"] = dlg
    return _out(out)


def cmd_reply(args: argparse.Namespace) -> int:
    from agents_workspace.inbox import reply_task

    task = reply_task(
        _ws(),
        args.task_id,
        result=args.result or "",
        reply_summary=args.summary or "",
        status=args.status,
    )
    return _out({"ok": True, "task_id": task["id"], "owner": task.get("owner"), "status": task.get("status")})


_HELP_JSON = {
    "name": "persona",
    "description": "Persona discovery and workspace inbox messaging.",
    "commands": {
        "list": {"usage": "list", "side_effects": "read-only"},
        "inbox": {
            "usage": "inbox [PERSONA] [--status STATUS]",
            "side_effects": "read-only",
            "parameters": {
                "type": "object",
                "properties": {
                    "persona": {"type": "string"},
                    "status": {"type": "string", "description": "open|running|done|failed"},
                },
            },
        },
        "send": {
            "usage": "send TO BODY [--conversation CONV_ID] [--parent MSG_ID] [--kind request|handoff|note]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "body": {"type": "string"},
                    "conversation": {"type": "string"},
                    "parent": {"type": "string"},
                    "kind": {"type": "string", "enum": ["request", "handoff", "note"]},
                },
                "required": ["to", "body"],
            },
        },
        "ask": {
            "usage": "ask TO PROMPT [--timeout SEC]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "prompt": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["to", "prompt"],
            },
        },
        "handoff": {
            "usage": "handoff --to PERSONA (--task-id TSK | --title T [--note N]) [--wake]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "task_id": {"type": "string"},
                    "title": {"type": "string"},
                    "note": {"type": "string"},
                    "wake": {"type": "boolean"},
                },
                "required": ["to"],
            },
        },
        "reply": {
            "usage": "reply TASK_ID [--result TEXT] [--status STATUS]",
            "side_effects": "mutating",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "result": {"type": "string"},
                    "summary": {"type": "string"},
                    "status": {"type": "string"},
                },
                "required": ["task_id"],
            },
        },
    },
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner.persona_tool")
    parser.add_argument("--help-json", action="store_true")
    sub = parser.add_subparsers(dest="action")

    sub.add_parser("list").set_defaults(fn=cmd_list)

    ib = sub.add_parser("inbox")
    ib.add_argument("persona", nargs="?", default="")
    ib.add_argument("--persona", dest="persona_flag", default="")
    ib.add_argument("--status", default="")
    ib.set_defaults(fn=cmd_inbox)

    sd = sub.add_parser("send")
    sd.add_argument("to")
    sd.add_argument("body")
    sd.add_argument("--conversation", default="")
    sd.add_argument("--parent", default="")
    sd.add_argument("--kind", default="request", choices=("request", "handoff", "note"))
    sd.set_defaults(fn=cmd_send)

    ak = sub.add_parser("ask")
    ak.add_argument("to")
    ak.add_argument("prompt")
    ak.add_argument("--timeout", type=float, default=300)
    ak.set_defaults(fn=cmd_ask)

    hd = sub.add_parser("handoff")
    # Tool calls pass required fields by position, older callers use --to.
    hd.add_argument("to", nargs="?", default="")
    hd.add_argument("--to", dest="to_flag", default="")
    hd.add_argument("--task-id", dest="task_id", default="")
    hd.add_argument("--title", default="")
    hd.add_argument("--note", default="")
    hd.add_argument("--wake", action="store_true")
    hd.set_defaults(fn=cmd_handoff)

    rp = sub.add_parser("reply")
    rp.add_argument("task_id")
    rp.add_argument("--result", default="")
    rp.add_argument("--summary", default="")
    rp.add_argument("--status", default="done", choices=("done", "failed"))
    rp.set_defaults(fn=cmd_reply)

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
