"""Interactive orchestrator capability boundary.

``AGENTS_ORCHESTRATOR_MODE=1`` marks the always-available Main-Klanker
control-plane turn. That turn stays responsive: orchestration, memory,
missions, jobs, specialists, and lightweight status reads remain inline,
while host execution and browser control are forced onto a specialist job.
The mode is opt-in; every catalog and execution check is byte-compatible
when it is unset or false.
"""

from __future__ import annotations

import json
import os
from typing import Any

_TRUTHY = {"1", "true", "yes", "on"}

ORCHESTRATOR_PROMPT_NOTE = (
    "Orchestrator mode is active (AGENTS_ORCHESTRATOR_MODE=1): you are the "
    "interactive control plane, not the execution worker. Use only fast "
    "orchestrator tools inline (memory/omnisearch, mission.*, specialist.*, "
    "job.*, persona.list/inbox, calendar.list, and read-only status). Never "
    "run terminal, browser, filesystem, process, git, or other heavy/mutating "
    "execution inline; dispatch that work through specialist.delegate or "
    "job.dispatch. Dispatched specialist jobs run with this boundary off."
)

_MEMORY_SERVERS = {"memory", "agents_memory"}
_CALENDAR_SERVERS = {"calendar", "agents_calendar"}
_BROWSER_SERVERS = {"browser", "agents_browser"}
_BROWSER_SEARCH_LEAVES = {"search", "web_search", "browser_search", "browser_web_search"}
_EXACT_STATUS_MODULES = {
    "mcp.schedule.list",
    "mcp.model.current",
    "mcp.model.list",
    "skill.list",
    "skill.catalog",
    "mcp.traces.audit",
    "mcp.traces.inspect",
    "mcp.traces.sessions",
    "mcp.traces.stats",
    "mcp.traces.verify",
}
_STATUS_COMMANDS = {
    "mcp.calendar": {"list"},
    "mcp.model": {"current", "list"},
    "mcp.traces": {"audit", "inspect", "sessions", "stats", "verify"},
}


def enabled() -> bool:
    """True only for an explicit opt-in truthy value."""
    return os.environ.get("AGENTS_ORCHESTRATOR_MODE", "").strip().lower() in _TRUTHY


def _name(module_or_name: Any) -> str:
    if isinstance(module_or_name, dict):
        return str(module_or_name.get("name") or "").strip().lower()
    return str(module_or_name or "").strip().lower()


def _parts(name: str) -> list[str]:
    return [part for part in name.split(".") if part]


def _leaf(name: str) -> str:
    parts = _parts(name)
    return parts[-1] if parts else ""


def _server(name: str) -> str:
    parts = _parts(name)
    if len(parts) >= 3 and parts[0] == "mcp":
        return parts[1].replace("-", "_")
    return ""


def _unwrap(arguments: Any) -> Any:
    if isinstance(arguments, dict) and set(arguments) == {"arguments"}:
        return _unwrap(arguments.get("arguments"))
    return arguments


def command_token(arguments: Any) -> str:
    """Best-effort declared-command token for command-routed manifests."""
    args = _unwrap(arguments)
    if isinstance(args, str):
        return args.strip().lower()
    if isinstance(args, list):
        return str(args[0]).strip().lower() if args else ""
    if not isinstance(args, dict):
        return ""
    argv = args.get("argv")
    if isinstance(argv, list) and argv:
        return str(argv[0]).strip().lower()
    for key in ("command", "command_name", "cmd", "action", "subcommand"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return ""


def _is_memory(name: str) -> bool:
    return (
        name == "memory"
        or name.startswith("memory.")
        or name == "mcp.memory"
        or name.startswith("mcp.memory.")
        or _server(name) in _MEMORY_SERVERS
    )


def _is_browser(name: str) -> bool:
    server = _server(name)
    return (
        name == "mcp.browser"
        or name.startswith("mcp.browser.")
        or server in _BROWSER_SERVERS
    )


def _is_terminal(name: str) -> bool:
    return name in {"terminal", "mcp.terminal"} or name.startswith(
        ("terminal.", "mcp.terminal.")
    )


def _browser_search_allowed(name: str, arguments: Any = None) -> bool:
    leaf = _leaf(name)
    if leaf in _BROWSER_SEARCH_LEAVES:
        return True
    return name == "mcp.browser" and command_token(arguments) in {"search", "web_search"}


def _calendar_list_allowed(name: str, arguments: Any = None) -> bool:
    if name in {"calendar.list", "mcp.calendar.list"}:
        return True
    if _server(name) in _CALENDAR_SERVERS and _leaf(name) in {
        "list",
        "list_events",
        "calendar_list",
    }:
        return True
    return name == "mcp.calendar" and command_token(arguments) == "list"


def orchestrator_module_allowed(module_or_name: Any, arguments: Any = None) -> bool:
    """Whether one catalog module may run inline in orchestrator mode.

    The default is deny. Memory is the explicit exception even for writes:
    orchestrator memory capture is a control-plane fact write, not job
    execution. Browser access is narrowed to the fast web-search command;
    interactive browser control is always specialist work.
    """
    if not enabled():
        return True
    name = _name(module_or_name)
    if not name:
        return False
    if _is_browser(name):
        return _browser_search_allowed(name, arguments)
    if _is_terminal(name):
        return False
    if name.startswith(("specialist.", "job.", "mission.")):
        return True
    if name in {"persona.list", "persona.inbox"}:
        return True
    if (
        name == "omnisearch"
        or name.startswith("omnisearch.")
        or _server(name) in {"omnisearch", "agents_omnisearch"}
        or _leaf(name) == "omnisearch"
        or _is_memory(name)
    ):
        return True
    if _calendar_list_allowed(name, arguments):
        return True
    if name in _EXACT_STATUS_MODULES:
        return True
    status_commands = _STATUS_COMMANDS.get(name)
    if status_commands and command_token(arguments) in status_commands:
        return True
    return False


def filter_orchestrator_modules(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Catalog/prompt view with blocked execution tools removed."""
    if not enabled():
        return list(rows)
    return [row for row in rows if orchestrator_module_allowed(row)]


def preblocked_execution_name(name: str, arguments: Any = None) -> bool:
    """Conservative pre-resolution check for dotted heavy execution names.

    Aliases such as ``mcp_terminal`` must reach module resolution so their
    canonical name can be checked. This pre-check exists only to turn
    well-known dotted subtool names that have no module row (for example
    ``mcp.terminal.run`` or ``mcp.browser.open``) into the correct offload
    refusal instead of an unknown-module error.
    """
    if not enabled():
        return False
    clean = str(name or "").strip().lower()
    if _is_terminal(clean):
        return True
    return _is_browser(clean) and not _browser_search_allowed(clean, arguments)


def refusal_text(name: str) -> str:
    """Structured, model-actionable refusal for an inline execution tool."""
    payload = {
        "error": "orchestrator_tool_refused",
        "tool": str(name or "").strip(),
        "mode": "AGENTS_ORCHESTRATOR_MODE=1",
        "reason": (
            "heavy, long-running, mutating, or host-local execution is blocked "
            "on the interactive orchestrator"
        ),
        "action": "dispatch a specialist job instead of retrying inline",
        "dispatch_tools": {
            "specialist.delegate": {
                "required": ["specialist", "task_brief"],
                "optional": ["mission_id", "title", "workspace_id"],
            },
            "job.dispatch": {
                "required": ["task"],
                "optional": ["specialist", "mission_id", "title", "workspace_id"],
            },
        },
        "allowed_inline": (
            "memory.* / omnisearch, mission.*, specialist.*, job.*, "
            "persona.list/inbox, calendar.list, lightweight read-only status"
        ),
    }
    return "refused: " + json.dumps(payload, ensure_ascii=False, sort_keys=True)
