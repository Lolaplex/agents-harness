"""FastMCP server for agents-harness. Same shape as agents-memory / agents-traces."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from typing import Any

try:
    # Zero-dep stdlib shim (wave-24): preferred when agents-workspace>=0.3 is present.
    from agents_workspace.mcpserve import MCPServer as FastMCP
except ImportError:  # pragma: no cover - legacy fallback
    from mcp.server.fastmcp import FastMCP

from .approval import gate_module
from .executor import execute_job, list_schedules, present_job_result
from .helpjson import with_discovered_commands
from .loop import build_payload
from .modules import find_module, list_modules
from .orchestrator import mode as orchestrator_mode
from .providers import list_providers
from . import session_gate
from .user_profile import load_user_profile

mcp = FastMCP("agents-harness")
try:
    from . import __version__
    from .updates import attach_mcp_update_notice

    attach_mcp_update_notice(mcp, "agents-harness", __version__)
except Exception:
    pass



@mcp.tool()
def list_harness_modules() -> str:
    """List Cordis job modules (mcp, skill, a2a) and scheduled care jobs."""
    modules = [
        {"name": m["name"], "kind": m["kind"], "when": m["when"], "verb": m["verb"]}
        for m in list_modules()
    ]
    schedules = [
        {"name": s["name"], "cadence": s["cadence"], "verb": s["verb"]}
        for s in list_schedules()
    ]
    providers = [
        {"name": p["name"], "kind": p["kind"], "verb": p["verb"]}
        for p in list_providers()
    ]
    return json.dumps(
        {"modules": modules, "schedules": schedules, "providers": providers}, indent=2
    )


@mcp.tool()
def assemble_session(
    channel: str = "local",
    user: str = "",
    session: str = "",
    message: str = "",
    project: str = "",
    limit: int = 24,
) -> str:
    """Rebuild chat-completions messages from the trace for this channel/user/project."""
    sid = session
    user_id = ""
    start_date = ""
    alias = ""
    profile = load_user_profile()
    if not sid:
        if not user:
            return json.dumps({"error": "session or user is required"})
        try:
            from agents_traces.identity import IdentityStore, session_has_events
        except ImportError:
            return json.dumps({"error": "agents-traces not installed"})
        resolved = IdentityStore().resolve(
            channel=channel,
            user=user,
            session=session,
            project=project.strip(),
            legacy_exists=session_has_events,
        )
        sid = resolved.session.id
        user_id = resolved.user.id
        start_date = resolved.session.start_date
        alias = resolved.alias
    try:
        payload = build_payload(
            sid,
            message,
            limit=limit,
            user_id=user_id,
            user_display=profile.get("display", ""),
            work=profile.get("work", ""),
            project=project.strip(),
            timezone_name=profile.get("timezone", ""),
            aliases=[alias] if alias else [],
            start_date=start_date,
        )
    except ImportError:
        return json.dumps({"error": "agents-traces not installed"})
    return json.dumps(
        {
            "session": sid,
            "user_id": user_id,
            "alias": alias,
            "start_date": start_date,
            "project": project.strip(),
            "messages": payload,
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def call_job(name: str, session: str = "") -> str:
    """Run one module or schedule by name. Cordis: CLI verb + exit code only.

    Same gates as ``runner.loop`` call_job: approval policy first, then
    the session host bind before any execution."""
    mod = find_module(name)
    if mod is not None:
        mod = with_discovered_commands(mod)
        allowed, denial = gate_module(mod, {}, session=session)
        if not allowed:
            return json.dumps({"error": denial})
        try:
            session_gate.maybe_bind(session, str(mod.get("name") or name), mod=mod)
        except session_gate.SessionGateError as exc:
            return json.dumps({"error": f"error: session host bind failed: {exc}"})
        res = present_job_result(execute_job(mod))
        return json.dumps(res, default=str)
    match = [s for s in list_schedules() if s["name"].lower() == name.lower()]
    if not match:
        return json.dumps({"error": f"no module or schedule named '{name}'"})
    sched = match[0]
    allowed, denial = gate_module(sched, {}, session=session)
    if not allowed:
        return json.dumps({"error": denial})
    try:
        session_gate.maybe_bind(session, str(sched.get("name") or name), mod=sched)
    except session_gate.SessionGateError as exc:
        return json.dumps({"error": f"error: session host bind failed: {exc}"})
    res = present_job_result(execute_job(sched))
    return json.dumps(res, default=str)


def _cordis_job(mod_name: str, arguments: dict, session: str = "") -> str:
    """Run one catalog module through the exact loop call_job path.

    Approval policy, session-bind gate, argv mapping, execution, and receipt
    shaping all live in ``runner.cordis_tools.run_cordis_tool`` — foreign ACP
    agents and harness-native turns execute the same implementation."""
    from .cordis_tools import run_cordis_tool

    envelope = {"name": mod_name, "arguments": arguments}
    call = {"function": {"arguments": json.dumps(envelope, ensure_ascii=False)}}
    outcome = run_cordis_tool("call_job", call, session=session)
    return str(outcome.text)


@mcp.tool()
def persona_list(session: str = "") -> str:
    """List workspace personas: ids, roles, and peer policy. Exact persona ids
    are required by persona_send/persona_ask/persona_handoff."""
    return _cordis_job("persona.list", {}, session=session)


@mcp.tool()
def persona_inbox(persona: str = "", status: str = "", session: str = "") -> str:
    """Read one persona's inbox tasks/messages without mutating them.
    ``persona`` defaults to the server's AGENTS_PERSONA; ``status`` filters
    open|running|done|failed."""
    args: dict = {}
    if persona.strip():
        args["persona"] = persona.strip()
    if status.strip():
        args["status"] = status.strip()
    return _cordis_job("persona.inbox", args, session=session)


@mcp.tool()
def persona_send(
    to: str,
    body: str,
    conversation: str = "",
    parent: str = "",
    kind: str = "",
    session: str = "",
) -> str:
    """Asynchronous persona message: writes/enqueues and returns without
    waiting for a reply. The sender is host-controlled AGENTS_PERSONA.
    ``kind`` is request|handoff|note (default request)."""
    args: dict = {"to": to, "body": body}
    if conversation.strip():
        args["conversation"] = conversation.strip()
    if parent.strip():
        args["parent"] = parent.strip()
    if kind.strip():
        args["kind"] = kind.strip()
    return _cordis_job("persona.send", args, session=session)


@mcp.tool()
def persona_ask(to: str, prompt: str, timeout: float = 0, session: str = "") -> str:
    """Synchronous persona consultation: use when the answer is needed in this
    turn. Spawns a one-turn consult as the target persona and waits up to
    ``timeout`` seconds (default 300)."""
    args: dict = {"to": to, "prompt": prompt}
    if timeout:
        args["timeout"] = timeout
    return _cordis_job("persona.ask", args, session=session)


@mcp.tool()
def persona_handoff(
    to: str,
    task_id: str = "",
    title: str = "",
    note: str = "",
    wake: bool = False,
    session: str = "",
) -> str:
    """Transfer task ownership to another persona. With ``task_id`` an existing
    tsk_<id> moves; omit it to create a new task owned by ``to`` (then ``title``
    names it). ``wake=true`` starts the receiving persona now."""
    args: dict = {"to": to}
    if task_id.strip():
        args["task_id"] = task_id.strip()
    if title.strip():
        args["title"] = title.strip()
    if note.strip():
        args["note"] = note.strip()
    if wake:
        args["wake"] = True
    return _cordis_job("persona.handoff", args, session=session)


def specialist_list(session: str = "") -> str:
    """List the specialists of this workspace: id, role, model. Look here
    before you hand out work or create a new role."""
    return _cordis_job("specialist.list", {}, session=session)


def specialist_delegate(
    specialist: str,
    task_brief: str,
    title: str = "",
    provider: str = "",
    model: str = "",
    reasoning: str = "",
    continue_task: str = "",
    session: str = "",
) -> str:
    """Hand one job to a specialist. It runs in the background and its result
    comes back into this chat by itself, so end your turn after handing out.
    ``continue_task`` is the task_id of a finished job: same specialist, next
    round, memory kept. Leave provider/model/reasoning empty for the default."""
    args = {"specialist": specialist, "task_brief": task_brief}
    for key, value in (("title", title), ("provider", provider), ("model", model),
                       ("reasoning", reasoning), ("continue_task", continue_task)):
        if value.strip():
            args[key] = value.strip()
    return _cordis_job("specialist.delegate", args, session=session)


def specialist_spawn(slug: str, role_prompt: str, session: str = "") -> str:
    """Create a lasting specialist role. Only for work that will come back."""
    return _cordis_job(
        "specialist.spawn", {"slug": slug, "role_prompt": role_prompt}, session=session)


def workspace_list(session: str = "") -> str:
    """List workspaces, their latest chats, and later notes."""
    return _cordis_job("workspace.list", {}, session=session)


def workspace_create(name: str, session: str = "") -> str:
    """Create a workspace after the user agreed."""
    return _cordis_job("workspace.create", {"name": name}, session=session)


def chat_start(workspace: str, text: str, title: str = "", then: str = "", session: str = "") -> str:
    """Start a chat in a workspace. The text must stand alone.

    then: only when something is left to do here after the chat is finished,
    or the user asked to hear the result here.
    """
    args = {"workspace": workspace, "text": text}
    for key, value in (("title", title), ("then", then)):
        if value.strip():
            args[key] = value.strip()
    return _cordis_job("chat.start", args, session=session)


def team_start(workspace: str, text: str, members: str, title: str = "", then: str = "",
               session: str = "") -> str:
    """Start a chat in a workspace where several agents discuss a task.

    members: one line each, 2 to 6, the first leads: an agent id from
    workspace_list, or "Name: what they do" for a new one. Or the id of one
    saved team. then: as in chat_start.
    """
    args = {"workspace": workspace, "text": text, "members": members}
    for key, value in (("title", title), ("then", then)):
        if value.strip():
            args[key] = value.strip()
    return _cordis_job("team.start", args, session=session)


def chat_continue(session: str, text: str, workspace: str = "", then: str = "") -> str:
    """Continue an existing chat. The text must stand alone. then: as in chat_start."""
    args = {"session": session, "text": text}
    for key, value in (("workspace", workspace), ("then", then)):
        if value.strip():
            args[key] = value.strip()
    return _cordis_job("chat.continue", args, session=session)


def later_add(workspace: str, text: str, session: str = "") -> str:
    """Note something for later in a workspace."""
    return _cordis_job("later.add", {"workspace": workspace, "text": text}, session=session)


def later_remove(id: str, session: str = "") -> str:
    """Remove a later note by id."""
    return _cordis_job("later.remove", {"id": id}, session=session)


# Only a lead hands out specialist work; only the home chat owns workspaces.
if orchestrator_mode() == "lead":
    for _tool in (specialist_list, specialist_delegate, specialist_spawn):
        mcp.tool()(_tool)
if orchestrator_mode() == "home":
    for _tool in (workspace_list, workspace_create, chat_start, team_start, chat_continue, later_add, later_remove):
        mcp.tool()(_tool)


def _plugin_tool(module: str) -> Callable[..., str]:
    def run(**arguments: Any) -> str:
        return _cordis_job(module, arguments)

    return run


def _offer_plugin_tools() -> None:
    """Give an external agent the tools of the plugins switched on here.

    Such an agent never sees the module catalog. The tools keep their own
    names and parameters and run through the same gates as everywhere else."""
    for mod in list_modules():
        server, tool = str(mod.get("mcp_server") or ""), str(mod.get("mcp_tool") or "")
        if mod.get("kind") != "mcp_remote" or not server.startswith("plugin-") or not tool:
            continue
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.removeprefix('plugin-')}_{tool}")

        mcp.add_tool(_plugin_tool(str(mod["name"])), name=name, description=str(mod.get("rests_on") or name))
        mcp._tool_manager.get_tool(name).inputSchema = mod.get("parameters") or {"type": "object"}


def main() -> None:
    try:
        _offer_plugin_tools()
    except Exception as exc:  # noqa: BLE001 - a broken plugin must not take the other tools along
        print(f"plugin tools not available: {type(exc).__name__}: {exc}", file=sys.stderr)
    mcp.run()


if __name__ == "__main__":
    main()
