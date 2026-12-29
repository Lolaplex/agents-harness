"""Three always-on Cordis tools: list_catalog, load_schema, call_job."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Any

from .approval import call_is_mutator, gate_module
from .catalog import catalog_domain
from .fence import HarnessError, HarnessMessage
from .executor import execute_job
from .helpjson import declared_argv, select_command, with_discovered_commands
from .modules import find_module, find_module_for_tool, list_modules, openai_tool_name
from .orchestrator import (
    filter_orchestrator_modules,
    orchestrator_module_allowed,
    preblocked_execution_name,
    refusal_text as orchestrator_refusal_text,
)
from .toolsets import (
    command_allowed,
    filter_modules,
    filter_room_modules,
    module_allowed,
    room_module_allowed,
)
from .receipts import harness_failure, make_receipt, subprocess_succeeded
from .redact import redact_tool_output
from . import session_gate
from .pre_pr import pre_pr_report
from .retrieve import annotate_clip, read_content, render_read_result
from .search_report import search_notice, strip_search_tags
from .skills import format_skill_list, load_skill

_SKILL_MODULES = ("skill.list", "skill.load", "skill.catalog")
_PRE_PR = "repo.pre_pr"

CORDIS_TOOL_NAMES = ("list_catalog", "load_schema", "call_job", "clarify")


def _is_browser_cli_mirror(row: dict[str, Any]) -> bool:
    name = str(row.get("name") or "").strip().lower()
    kind = str(row.get("kind") or "").strip().lower()
    return kind != "mcp_remote" and (name == "mcp.browser" or name.startswith("mcp.browser."))


def _is_live_agents_browser_entry(row: dict[str, Any]) -> bool:
    name = str(row.get("name") or "").strip().lower()
    kind = str(row.get("kind") or "").strip().lower()
    return kind == "mcp_remote" and name.startswith("mcp.agents-browser.")


def _dedupe_browser_cli_mirrors(
    rows: list[dict[str, Any]],
    query: str = "",
    *,
    live_present: bool | None = None,
) -> list[dict[str, Any]]:
    if query.strip().lower() == "mcp.browser.argv":
        return rows
    if live_present is None:
        live_present = any(_is_live_agents_browser_entry(row) for row in rows)
    if not live_present:
        return rows
    return [row for row in rows if not _is_browser_cli_mirror(row)]


_LIST_CATALOG_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {
            "type": "string",
            "description": "Optional filter: mcp, skill, a2a, schedule",
        },
        "query": {
            "type": "string",
            "description": "Optional module/domain filter (for example mcp.memory or mcp.browser)",
        },
    },
}

_LOAD_SCHEMA_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Cordis module name (e.g. mcp.memory.search)",
        }
    },
    "required": ["name"],
}

_CALL_JOB_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Cordis module name from the catalog",
        },
        "arguments": {
            "type": "object",
            "description": "Module-specific arguments (e.g. query for search)",
        },
    },
    "required": ["name"],
}

_CLARIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {
            "type": "string",
            "description": "The clarifying question to ask the user",
        },
        "options": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Optional answer choices; channels that support it render them as buttons",
        },
    },
    "required": ["question"],
}


def openai_cordis_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_catalog",
                "description": "List Cordis job modules available on this machine",
                "parameters": _LIST_CATALOG_SCHEMA,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "load_schema",
                "description": "Load parameter schema for one catalog module by name",
                "parameters": _LOAD_SCHEMA_SCHEMA,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "call_job",
                "description": (
                    "Run one catalog module by name. Unknown names fail closed. "
                    "Use exact parameter names from the pinned examples or "
                    "load_schema; invented or missing required parameters are "
                    "rejected with the valid names."
                ),
                "parameters": _CALL_JOB_SCHEMA,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "clarify",
                "description": (
                    "Pause the turn and ask the user a structured question when "
                    "their request is ambiguous. Options are rendered as buttons "
                    "where the channel supports it. The turn ends with the question."
                ),
                "parameters": _CLARIFY_SCHEMA,
            },
        },
    ]


def _parse_arguments(call: dict[str, Any]) -> dict[str, Any]:
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    raw = fn.get("arguments") or "{}"
    if isinstance(raw, str):
        try:
            args = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {"arguments": raw.strip()}
    elif isinstance(raw, (dict, list)):
        args = raw
    else:
        args = {}
    return args if isinstance(args, dict) else {"arguments": args}


def _cli_flag_set(val: Any) -> bool:
    """True for a boolean CLI switch. False, missing, and the string false stay off."""
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val == 1
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return False


# Modules with hand-written tolerant argument mappers in _arguments_to_argv
# (deliberate synonym compatibility). Schema-strict unknown-key rejection
# would break those documented shapes, so they are exempt from it — missing
# required keys still fail loud everywhere.
_TOLERANT_MAPPER_MODULES = frozenset(
    {"mcp.terminal", "mcp.memory.add", "mcp.memory.read", "mcp.schedule.add"}
)

# Envelope/control keys that never reach the tool itself: the call_job
# module selector, command routers, and the raw-argv escape hatch.
_META_KEYS = ("command", "command_name", "subcommand", "cmd", "name", "argv", "action")


def _validate_job_args(mod: dict[str, Any], job_args: Any) -> str:
    """Schema-driven argument check. Returns error text, empty when clean.

    Small models invent friendlier parameter names instead of loading the
    schema; the tool then fails deep inside with a shape error the model
    often cannot parse into a corrected retry. Failing loud here — before
    approval and execution — hands back the valid names in the same turn.
    Only presence is checked, never types: nested shapes stay the tool's
    own contract.

    The contract layer is the resolved command spec, not the module's
    top-level ``parameters``: command-routed modules carry a router envelope
    there (``command``/``argv``), which would reject every legitimate direct
    call. Modules whose commands exist but resolve none stay unvalidated —
    guessing the wrong contract is worse than none."""
    if not isinstance(job_args, dict):
        return ""
    commands = mod.get("commands")
    # `commands_from` modules are command-routed even when runtime discovery
    # yields nothing: their top-level schema documents the router envelope
    # (command/argv), never a callable contract.
    has_commands = (isinstance(commands, dict) and bool(commands)) or bool(
        mod.get("commands_from")
    )
    required: list[str] = []
    if has_commands:
        selected = select_command(mod, job_args)
        if selected is None:
            return ""
        spec = selected[1]
        schema = spec.get("parameters") if isinstance(spec.get("parameters"), dict) else {}
        # command specs may drop `required` for argv building (positional vs
        # flagged); borrow it from the module level when both levels declare
        # the same property set — i.e. the same contract copied down.
        required = [str(k) for k in (schema.get("required") or [])]
        top = mod.get("parameters") if isinstance(mod.get("parameters"), dict) else {}
        top_props = top.get("properties") if isinstance(top.get("properties"), dict) else {}
        spec_props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        if not required and top_props and set(top_props) == set(spec_props):
            required = [str(k) for k in (top.get("required") or [])]
    else:
        schema = mod.get("parameters")
        if not isinstance(schema, dict):
            return ""
        required = [str(k) for k in (schema.get("required") or [])]
    raw_props = schema.get("properties")
    props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
    if not props:
        return ""
    # Raw-argv escape hatch: caller passed CLI tokens in `argv` for a spec
    # whose own contract does not declare an `argv` parameter (e.g.
    # mcp.terminal write/edit/read). Named required keys live inside the
    # argv tokens, not at the top level of job_args; the CLI validates them.
    raw_argv_passthrough = (
        isinstance(job_args.get("argv"), list)
        and bool(job_args.get("argv"))
        and "argv" not in props
    )
    terminal_command_alias = (
        str(mod.get("name") or "") == "mcp.terminal.run"
        and "argv" not in job_args
        and bool(job_args.get("command") or job_args.get("cmd"))
    )
    missing = (
        []
        if raw_argv_passthrough or terminal_command_alias
        else [k for k in required if k in props and k not in job_args]
    )
    open_world = schema.get("additionalProperties") is True
    tolerant = str(mod.get("name") or "") in _TOLERANT_MAPPER_MODULES
    unknown = (
        []
        if (open_world or tolerant)
        else [k for k in job_args if k not in props and k not in _META_KEYS]
    )
    if not missing and not unknown:
        return ""
    parts = []
    if missing:
        parts.append("missing required: " + ", ".join(missing))
    if unknown:
        parts.append("unknown: " + ", ".join(unknown))
    valid = ", ".join(str(k) for k in props)
    return (
        f"call_job {mod.get('name')}: " + "; ".join(parts)
        + f". valid parameters: {valid}."
    )


def _powershell_line(line: str) -> str:
    """``line`` for Windows PowerShell 5.1: it knows no ``&&``, and a quoted
    program needs the call operator."""
    parts, quote, start = [], "", 0
    for index, char in enumerate(line):
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'":
            quote = char
        elif line.startswith("&&", index) and index >= start:
            parts.append(line[start:index].strip())
            start = index + 2
    parts.append(line[start:].strip())
    parts = [f"& {part}" if part[:1] in ('"', "'") else part for part in parts]
    out = parts.pop()
    if not parts:
        return out
    while parts:
        out = f"{parts.pop()}; if ($?) {{ {out}; }}"
    return out


def _terminal_run_argv(raw_cmd: Any) -> list[str]:
    """Shared tolerant shell-string/argv mapping for terminal run commands."""
    if isinstance(raw_cmd, str):
        cmd_str = raw_cmd.strip()
        while sys.platform == "win32" and cmd_str.split(" ", 1)[0] in ("run", "--"):
            cmd_str = cmd_str.partition(" ")[2].strip()
        if sys.platform == "win32" and cmd_str:
            # Splitting it like a Unix line would eat every backslash.
            return ["run", "--", "powershell", "-NoProfile", "-Command", _powershell_line(cmd_str)]
        # If command uses shell features ($VAR, |, &&, ;, >, <, `), wrap in shell
        has_shell_chars = any(ch in cmd_str for ch in ("$", "|", "&&", ";", ">", "<", "`"))
        if has_shell_chars:
            return ["run", "--", "sh", "-c", cmd_str]
        import shlex
        cmd_list = shlex.split(cmd_str)
    elif isinstance(raw_cmd, list):
        cmd_list = [str(a) for a in raw_cmd]
    else:
        cmd_list = []
    # Strip leading 'run' or '--' if LLM repeated them
    while cmd_list and cmd_list[0] in ("run", "--"):
        cmd_list.pop(0)
    return ["run", "--"] + cmd_list if cmd_list else []


def _in_folder(argv: list[str], arguments: dict[str, Any]) -> list[str]:
    folder = str(arguments.get("cwd") or "").strip()
    return [argv[0], "--cwd", folder, *argv[1:]] if folder and argv else argv


def _arguments_to_argv(mod: dict[str, Any], arguments: Any) -> list[str]:
    if arguments is None or arguments == "" or arguments == []:
        return []
    if isinstance(arguments, str):
        return [arguments.strip()] if arguments.strip() else []
    if isinstance(arguments, list):
        return [str(a) for a in arguments if str(a).strip()]
    if not isinstance(arguments, dict):
        return []

    # Unwrap single wrapper key: {"arguments": ...}
    if len(arguments) == 1 and "arguments" in arguments:
        inner = arguments["arguments"]
        if isinstance(inner, dict):
            arguments = inner
        elif isinstance(inner, list):
            return [str(a) for a in inner if str(a).strip()]
        elif isinstance(inner, str):
            return [inner.strip()] if inner.strip() else []

    name = str(mod.get("name") or "")
    if name == "mcp.terminal.run" and "argv" not in arguments:
        raw_exact = arguments.get("command") or arguments.get("cmd") or ""
        if raw_exact:
            return _in_folder(_terminal_run_argv(raw_exact), arguments)

    built = declared_argv(mod, arguments)
    if built is not None:
        return built

    if name == "mcp.terminal":
        raw_cmd = arguments.get("argv") or arguments.get("command") or arguments.get("cmd") or []
        return _in_folder(_terminal_run_argv(raw_cmd), arguments)
    if name == "mcp.memory.add":
        if "argv" in arguments and isinstance(arguments["argv"], list):
            arg_list = [str(a) for a in arguments["argv"]]
            while arg_list and arg_list[0] == "add":
                arg_list.pop(0)
            return arg_list
        fact = arguments.get("fact")
        if fact in (None, "") and arguments.get("text") not in (None, ""):
            fact = arguments.get("text")
        if fact not in (None, ""):
            out = [str(fact)]
            for k in ("kind", "name", "project", "collection"):
                val = arguments.get(k)
                if val not in (None, ""):
                    out.extend([f"--{k}", str(val)])
            return out
    if name == "mcp.memory.read":
        file_val = (
            arguments.get("file_id")
            or arguments.get("file")
            or arguments.get("path")
            or arguments.get("filename")
            or arguments.get("target")
        )
        if file_val not in (None, ""):
            return [str(file_val).strip()]
    if "argv" in arguments and isinstance(arguments["argv"], list):
        return [str(a) for a in arguments["argv"]]

    if name == "mcp.schedule.add":
        out = []
        for k in (
            "at",
            "text",
            "name",
            "cron",
            "natural",
            "cadence",
            "channel",
            "user",
            "verb",
            "timezone",
            "prompt",
            "session",
        ):
            val = arguments.get(k)
            if val not in (None, ""):
                out.extend([f"--{k}", str(val)])
        timeout = arguments.get("timeout_sec")
        if timeout in (None, ""):
            timeout = arguments.get("timeout")
        if timeout not in (None, ""):
            out.extend(["--timeout", str(timeout)])
        grace = arguments.get("grace_min")
        if grace in (None, ""):
            grace = arguments.get("grace")
        if grace not in (None, ""):
            out.extend(["--grace", str(grace)])
        if arguments.get("one_shot"):
            out.append("--one-shot")
        return out
    if name == "mcp.schedule.remove":
        target = arguments.get("name") or arguments.get("slug") or arguments.get("id") or ""
        return [str(target)] if target else []
    if name == "mcp.schedule.list":
        return []
    if name == "mcp.calendar.add":
        out = []
        summary = arguments.get("summary")
        dtstart = arguments.get("dtstart")
        dtend = arguments.get("dtend")
        if summary:
            out.extend(["--summary", str(summary)])
        if dtstart:
            out.extend(["--dtstart", str(dtstart)])
        if dtend:
            out.extend(["--dtend", str(dtend)])
        for k in ("calendar", "location", "description", "timezone"):
            val = arguments.get(k)
            if val not in (None, ""):
                out.extend([f"--{k}", str(val)])
        if _cli_flag_set(arguments.get("all_day")):
            out.append("--all-day")
        return out
    if name == "mcp.calendar.list":
        out = []
        start = arguments.get("from") or arguments.get("start")
        end = arguments.get("to") or arguments.get("end")
        if start:
            out.extend(["--from", str(start)])
        if end:
            out.extend(["--to", str(end)])
        for k in ("calendar", "timezone"):
            val = arguments.get(k)
            if val not in (None, ""):
                out.extend([f"--{k}", str(val)])
        return out
    if name == "mcp.calendar.calendars":
        return []
    if name == "mcp.calendar.update":
        out = []
        for flag, key in (
            ("--href", "href"),
            ("--etag", "etag"),
            ("--summary", "summary"),
            ("--dtstart", "dtstart"),
            ("--dtend", "dtend"),
            ("--location", "location"),
            ("--description", "description"),
            ("--timezone", "timezone"),
        ):
            val = arguments.get(key)
            if val not in (None, ""):
                out.extend([flag, str(val)])
        return out
    if name == "mcp.calendar.delete":
        out = []
        for flag, key in (("--href", "href"), ("--etag", "etag")):
            val = arguments.get(key)
            if val not in (None, ""):
                out.extend([flag, str(val)])
        return out
    query = str(arguments.get("query") or arguments.get("q") or "").strip()
    if query:
        return [query]
    params = mod.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    if isinstance(props, dict):
        out: list[str] = []
        for key in props:
            if key in arguments and arguments[key] not in (None, ""):
                out.append(str(arguments[key]))
        if out:
            return out
        # If no explicit prop matched, but arguments has a single string/list value
        if len(arguments) == 1:
            only_val = next(iter(arguments.values()))
            if isinstance(only_val, str) and only_val.strip():
                return [only_val.strip()]
            if isinstance(only_val, list):
                return [str(a) for a in only_val if str(a).strip()]
    return []


def _skill_arguments_name(job_args: Any) -> str:
    if isinstance(job_args, dict):
        if len(job_args) == 1 and "arguments" in job_args:
            return _skill_arguments_name(job_args["arguments"])
        return str(job_args.get("name") or job_args.get("skill") or "").strip()
    if isinstance(job_args, str):
        return job_args.strip()
    return ""


def _run_skill(mod_name: str, job_args: Any) -> str | None:
    if mod_name in ("skill.list", "skill.catalog"):
        return format_skill_list()
    return load_skill(_skill_arguments_name(job_args))


def _remote_arguments(job_args: Any) -> dict[str, Any]:
    if not isinstance(job_args, dict):
        return {}
    if set(job_args.keys()) == {"arguments"} and isinstance(job_args.get("arguments"), dict):
        return job_args["arguments"]
    inner = job_args.get("arguments")
    if isinstance(inner, dict) and "name" not in job_args:
        return inner
    return {k: v for k, v in job_args.items() if k != "name"}


def _visible_output(text: str, *, session_id: str = "") -> str:
    """Redact, then cap. Clipped bodies stay retrievable by digest."""
    return annotate_clip(redact_tool_output(text or ""), session_id=session_id)


def _job_visible_text(rec: dict[str, Any], *, failed: bool, session_id: str = "") -> tuple[str, str]:
    """Prefer the full stream. Fall back to the trace tail for older records.

    The first string is what the model sees. The second is the full redacted
    stream a receipt payload is taken from, before the cap.
    """
    if failed:
        full = rec.get("stderr")
        if not full:
            full = rec.get("stderr_tail") or rec.get("status") or "tool failed"
        redacted = redact_tool_output(str(full))
        return _visible_output(str(full), session_id=session_id), redacted
    full = rec.get("stdout")
    if full is None:
        full = rec.get("stdout_tail") or ""
    redacted = redact_tool_output(str(full))
    return _visible_output(str(full), session_id=session_id), redacted


@dataclass
class CordisOutcome:
    """In-process result. ``text`` is what ``handle_cordis_tool`` already returned."""

    text: str
    success: bool
    tool: str
    mutating: bool
    arguments: Any
    receipt_source: str = ""
    notice: str = ""
    clarify: dict[str, Any] | None = None
    artifacts: list[dict[str, Any]] = field(default_factory=list)


def _outcome(
    text: str,
    *,
    success: bool,
    tool: str,
    mutating: bool = False,
    arguments: Any = None,
    receipt_source: str = "",
    notice: str = "",
    clarify: dict[str, Any] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
) -> CordisOutcome:
    return CordisOutcome(
        text=text,
        success=success,
        tool=tool,
        mutating=mutating,
        arguments=arguments if arguments is not None else {},
        receipt_source=receipt_source if receipt_source else text,
        notice=notice,
        clarify=clarify,
        artifacts=list(artifacts or []),
    )


def _read_int(value: Any, default: int) -> int | None:
    if value in (None, ""):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _run_read_content(arguments: Any, *, session: str) -> CordisOutcome:
    args = arguments if isinstance(arguments, dict) else {}
    if set(args.keys()) == {"arguments"} and isinstance(args.get("arguments"), dict):
        args = args["arguments"]
    digest = str(args.get("digest") or args.get("sha256") or "").strip()
    next_page = _cli_flag_set(args.get("next")) or _cli_flag_set(args.get("next_page"))
    has_offset = "offset" in args and args.get("offset") not in (None, "")
    if has_offset:
        offset: int | None = _read_int(args.get("offset"), 0)
        if offset is None:
            return _outcome(
                HarnessError("error: read_content offset must be an integer"),
                success=False,
                tool="read_content",
            )
    elif next_page or not digest:
        offset = None
        next_page = True
    else:
        offset = 0
    limit_kwargs: dict[str, Any] = {}
    if "limit" in args and args.get("limit") not in (None, ""):
        limit = _read_int(args.get("limit"), 0)
        if limit is None:
            return _outcome(
                HarnessError("error: read_content limit must be an integer"),
                success=False,
                tool="read_content",
            )
        limit_kwargs["limit"] = limit
    session_id = str(args.get("session_id") or args.get("session") or session or "")
    page = read_content(
        session_id,
        digest,
        offset=offset,
        next_page=next_page,
        **limit_kwargs,
    )
    text = render_read_result(page)
    return _outcome(text, success=bool(page.get("available")), tool="read_content", arguments=args)


def _artifact_workspace(workspace: Any) -> Any:
    if workspace is not None:
        return workspace
    try:
        from agents_workspace import Workspace

        return Workspace.from_env()
    except Exception:
        return None


def _extract_unclaimed_cli_artifacts(
    rec: dict[str, Any],
    *,
    workspace: Any,
    module: str,
    session: str,
    run: str,
) -> list[dict[str, Any]]:
    """Extract marker lines from execute_job records produced outside executor.

    Real subprocesses are already extracted in ``executor.execute_job``. This
    fallback keeps direct/test-doubled job records on the same contract without
    registering one file twice: extraction replaces the marker line in-place.
    """
    refs = rec.get("artifacts")
    out = [dict(row) for row in refs if isinstance(row, dict)] if isinstance(refs, list) else []
    stdout = rec.get("stdout")
    if not isinstance(stdout, str) or not stdout:
        return out
    try:
        from .artifacts import ARTIFACT_MARKER, extract_cli_artifacts

        if ARTIFACT_MARKER not in stdout:
            return out
        ws = _artifact_workspace(workspace)
        if ws is None:
            return out
        cleaned, claimed = extract_cli_artifacts(
            stdout,
            ws=ws,
            module=module,
            tool=module,
            session=session,
            run=run,
        )
        rec["stdout"] = cleaned
        out.extend(claimed)
        if claimed:
            rec["artifacts"] = list(out)
        return out
    except Exception:
        return out


def run_cordis_tool(
    name: str,
    call: dict[str, Any],
    *,
    default_user: str = "",
    default_channel: str = "",
    default_timezone: str = "",
    session: str = "",
    workspace: Any = None,
    room_mode: bool = False,
    run: str = "",
) -> CordisOutcome:
    """Execute one Cordis tool. Receipts are derived from this outcome."""
    tool = name.strip().lower()
    args = _parse_arguments(call)
    if tool == "clarify":
        question = str(args.get("question") or "").strip()
        if not question:
            return _outcome(
                HarnessError("error: clarify needs a non-empty question"),
                success=False,
                tool="clarify",
            )
        options = args.get("options")
        options = [str(o).strip() for o in options if str(o).strip()] if isinstance(options, list) else []
        return _outcome(
            HarnessMessage(
                "clarify: the turn ends here. Ask the user exactly this question "
                "and wait for their reply: " + question
            ),
            success=True,
            tool="clarify",
            arguments=args,
            clarify={"question": question, "options": options},
        )
    if tool == "list_catalog":
        kind = str(args.get("kind") or "").strip().lower()
        query = str(args.get("query") or args.get("domain") or "").strip().lower()
        rows = filter_room_modules(
            filter_modules(
                list_modules(), channel=default_channel, workspace=workspace
            ),
            room_mode=room_mode,
        )
        rows = filter_orchestrator_modules(rows)
        browser_live = any(_is_live_agents_browser_entry(row) for row in rows)
        if kind:
            rows = [m for m in rows if str(m.get("kind") or "").lower() == kind]
        explicit_browser_argv = query == "mcp.browser.argv"
        if query:
            names = {str(m.get("name") or "") for m in rows}
            rows = [
                m
                for m in rows
                if query in str(m.get("name") or "").lower()
                or catalog_domain(m, names).lower() == query
                or query in catalog_domain(m, names).lower()
                or query in str(m.get("mcp_server") or "").lower()
                or (explicit_browser_argv and _is_browser_cli_mirror(m))
            ]
        rows = _dedupe_browser_cli_mirrors(rows, query=query, live_present=browser_live)
        lines = []
        for m in rows:
            line = f"{m['name']}\tkind={m.get('kind')}\twhen={m.get('when')}\t{m.get('rests_on', '')}"
            if m.get("agent_instructions_trusted") is True and str(m.get("agent_instructions") or "").strip():
                line += "\tinstructions=yes"
            lines.append(line)
        text = _visible_output("\n".join(lines) if lines else "(empty catalog)", session_id=session)
        return _outcome(text, success=True, tool="list_catalog", arguments=args)
    if tool == "load_schema":
        mod_name = str(args.get("name") or "").strip()
        mod = find_module(mod_name)
        if mod is None:
            return _outcome(f"unknown module {mod_name}", success=False, tool="load_schema")
        if not room_module_allowed(str(mod.get("name") or mod_name), room_mode=room_mode):
            return _outcome(
                HarnessError(f"refused: module {mod_name} is private outside shared rooms"),
                success=False,
                tool="load_schema",
            )
        if not module_allowed(
            str(mod.get("name") or mod_name),
            channel=default_channel,
            workspace=workspace,
        ):
            return _outcome(
                HarnessError(f"refused: module {mod_name} not in active toolset"),
                success=False,
                tool="load_schema",
            )
        schema = mod.get("parameters") or {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query or CLI argument"}
            },
        }
        payload = {
            "name": mod["name"],
            "kind": mod.get("kind"),
            "verb": mod.get("verb"),
            "tool_name": openai_tool_name(mod),
            "parameters": schema,
        }
        if mod.get("agent_instructions_trusted") is True and str(mod.get("agent_instructions") or "").strip():
            payload["agent_instructions"] = str(mod.get("agent_instructions") or "").strip()
        body = json.dumps(payload, ensure_ascii=False, indent=2)
        return _outcome(
            _visible_output(body, session_id=session),
            success=True,
            tool="load_schema",
            arguments=args,
        )
    if tool == "read_content":
        return _run_read_content(args, session=session)
    if tool == "call_job":
        mod_name = str(args.get("name") or "").strip()
        if is_cordis_tool(mod_name) and mod_name != "call_job":
            inner_call = {"function": {"arguments": args.get("arguments") or args}}
            inner = run_cordis_tool(
                mod_name,
                inner_call,
                default_user=default_user,
                default_channel=default_channel,
                default_timezone=default_timezone,
                session=session,
                workspace=workspace,
                room_mode=room_mode,
                run=run,
            )
            return inner
        if mod_name == "read_content":
            return _run_read_content(args.get("arguments") if args.get("arguments") is not None else args, session=session)
        raw_job_args = args.get("arguments")
        if raw_job_args is None:
            raw_job_args = {k: v for k, v in args.items() if k != "name"}
        # UX pre-check: exact heavy dotted names may not exist as separate
        # modules (mcp.terminal.run, mcp.browser.open), but orchestrator mode
        # must still produce the offload refusal rather than an unknown-module
        # error. The canonical post-resolution check below is the security gate.
        if preblocked_execution_name(mod_name, raw_job_args):
            return _outcome(
                HarnessError(orchestrator_refusal_text(mod_name)),
                success=False,
                tool=mod_name or "call_job",
                arguments=raw_job_args,
            )
        mod = find_module(mod_name)
        if mod is None:
            mod = find_module_for_tool(mod_name)
        if mod is None:
            return _outcome(
                HarnessError(f"refused: unknown module {mod_name}"),
                success=False,
                tool=mod_name or "call_job",
            )
        if not orchestrator_module_allowed(mod, raw_job_args):
            return _outcome(
                HarnessError(orchestrator_refusal_text(str(mod.get("name") or mod_name))),
                success=False,
                tool=str(mod.get("name") or mod_name or "call_job"),
                arguments=raw_job_args,
            )
        if not room_module_allowed(str(mod.get("name") or mod_name), room_mode=room_mode):
            return _outcome(
                HarnessError(f"refused: module {mod_name} is private outside shared rooms"),
                success=False,
                tool=mod_name or "call_job",
            )
        if not module_allowed(
            str(mod.get("name") or mod_name),
            channel=default_channel,
            workspace=workspace,
        ):
            return _outcome(
                HarnessError(f"refused: module {mod_name} not in active toolset"),
                success=False,
                tool=mod_name or "call_job",
            )
        mod = with_discovered_commands(mod)
        job_args = args.get("arguments")
        if job_args is None:
            job_args = {k: v for k, v in args.items() if k != "name"}
        if not command_allowed(
            mod, job_args, channel=default_channel, workspace=workspace
        ):
            return _outcome(
                HarnessError(f"refused: command not in active toolset"),
                success=False,
                tool=mod_name or "call_job",
            )
        if str(mod.get("name") or mod_name) == _PRE_PR and isinstance(job_args, dict):
            running = _cli_flag_set(job_args.get("run"))
            mod = dict(mod)
            mod["side_effects"] = "mutating" if running else "read-only"
            mod["mutates"] = running
        if str(mod.get("name") or "") == "mcp.schedule.add" and isinstance(job_args, dict):
            job_args = dict(job_args)
            if not job_args.get("user") and default_user:
                job_args["user"] = default_user
            if not job_args.get("channel") and default_channel:
                job_args["channel"] = default_channel
            if not job_args.get("timezone") and default_timezone:
                job_args["timezone"] = default_timezone
        arg_error = _validate_job_args(mod, job_args)
        if arg_error:
            return _outcome(
                HarnessError(arg_error),
                success=False,
                tool=mod_name or "call_job",
                arguments=job_args,
            )
        mutating = call_is_mutator(mod, job_args)
        allowed, denial = gate_module(
            mod,
            job_args if isinstance(job_args, dict) else {"arguments": job_args},
            session=session,
            user=default_user,
            workspace=workspace,
        )
        tool_name = str(mod.get("name") or mod_name)
        if not allowed:
            return _outcome(
                HarnessError(redact_tool_output(denial)),
                success=False,
                tool=tool_name,
                mutating=mutating,
                arguments=job_args,
            )
        # Session host bind: after approval, before any execution. A
        # denied call returned above and never reaches this gate.
        try:
            session_gate.maybe_bind(session, tool_name, workspace, mod=mod)
        except session_gate.SessionGateError as exc:
            return _outcome(
                HarnessError(f"error: session host bind failed: {exc}"),
                success=False,
                tool=tool_name,
                mutating=mutating,
                arguments=job_args,
            )
        if tool_name in _SKILL_MODULES:
            loaded = _run_skill(tool_name, job_args)
            if loaded is None:
                missing = HarnessError(f"unknown skill {_skill_arguments_name(job_args)}")
                return _outcome(
                    missing,
                    success=False,
                    tool=tool_name,
                    mutating=mutating,
                    arguments=job_args,
                    receipt_source=missing,
                )
            text = _visible_output(loaded, session_id=session)
            return _outcome(
                text,
                success=not harness_failure(text),
                tool=tool_name,
                mutating=mutating,
                arguments=job_args,
                receipt_source=text,
            )
        if tool_name == "read_content":
            return _run_read_content(job_args, session=session)
        if tool_name == _PRE_PR:
            report, ok = pre_pr_report(job_args)
            text = _visible_output(report, session_id=session)
            return _outcome(
                text,
                success=ok and not harness_failure(text),
                tool=tool_name,
                mutating=mutating,
                arguments=job_args,
                receipt_source=report,
            )
        if str(mod.get("kind") or "") == "mcp_remote":
            from .artifacts import artifact_context
            from .mcp_client import RemoteToolError, call_remote

            try:
                with artifact_context(
                    ws=workspace,
                    module=tool_name,
                    tool=str(mod.get("mcp_tool") or ""),
                    session=session,
                    run=run,
                ):
                    remote_out = call_remote(
                        str(mod.get("mcp_server") or ""),
                        str(mod.get("mcp_tool") or ""),
                        _remote_arguments(job_args),
                    )
            except Exception as exc:
                message = HarnessError(f"error: mcp remote failed: {exc}")
                return _outcome(
                    message,
                    success=False,
                    tool=tool_name,
                    mutating=mutating,
                    arguments=job_args,
                    receipt_source=message,
                )
            failed = isinstance(remote_out, RemoteToolError)
            remote_artifacts = list(getattr(remote_out, "artifacts", []) or [])
            shown, source, notice = _search_visible(
                mod,
                job_args,
                remote_out or "",
                "",
                session_id=session,
            )
            return _outcome(
                shown,
                success=not failed,
                tool=tool_name,
                mutating=mutating,
                arguments=job_args,
                receipt_source=source,
                notice=notice,
                artifacts=remote_artifacts,
            )
        extra = _arguments_to_argv(mod, job_args)
        rec = execute_job(mod, extra_argv=extra or None, workspace=workspace)
        cli_artifacts = _extract_unclaimed_cli_artifacts(
            rec,
            workspace=workspace,
            module=tool_name,
            session=session,
            run=run,
        )
        ok = subprocess_succeeded(rec)
        notice = ""
        if ok:
            raw_out = rec.get("stdout")
            if raw_out is None:
                raw_out = rec.get("stdout_tail") or ""
            shown, source, notice = _search_visible(
                mod,
                job_args,
                str(raw_out),
                str(rec.get("stderr") or ""),
                session_id=session,
            )
        else:
            err = str(rec.get("stderr") or rec.get("stderr_tail") or "").strip()
            if err:
                shown, source = _job_visible_text(rec, failed=True, session_id=session)
            else:
                status = str(rec.get("status") or "").strip()
                if status.upper() == "TIMEOUT":
                    label = "error: timeout"
                elif not status or status.upper() == "SUCCESS":
                    label = "error: non-zero exit"
                elif status.lower().startswith("error:"):
                    label = status
                else:
                    label = f"error: {status}"
                shown = HarnessError(label)
                source = shown
        return _outcome(
            shown,
            success=ok and not harness_failure(shown),
            tool=tool_name,
            mutating=mutating,
            arguments=job_args,
            receipt_source=source,
            notice=notice,
            artifacts=cli_artifacts,
        )
    return _outcome(HarnessError(f"unknown cordis tool {name}"), success=False, tool=name)


def receipt_for(outcome: CordisOutcome) -> dict[str, Any] | None:
    success = bool(outcome.success) and not harness_failure(outcome.text) and not harness_failure(outcome.receipt_source)
    receipt = make_receipt(
        outcome.tool,
        outcome.arguments,
        outcome.receipt_source,
        success=success,
        mutating=outcome.mutating,
    )
    if receipt is not None and outcome.artifacts:
        receipt["artifacts"] = [dict(row) for row in outcome.artifacts]
    return receipt


def _search_visible(
    mod: dict[str, Any],
    job_args: Any,
    stdout: str,
    stderr: str,
    *,
    session_id: str,
) -> tuple[str, str, str]:
    """Page stdout. A search coverage line stays out of the paged body."""
    notice = search_notice(mod, job_args, stdout, stderr)
    body = strip_search_tags(stdout) if notice else stdout
    return _visible_output(body, session_id=session_id), redact_tool_output(body), notice


def handle_cordis_tool(
    name: str,
    call: dict[str, Any],
    *,
    default_user: str = "",
    default_channel: str = "",
    default_timezone: str = "",
    session: str = "",
    workspace: Any = None,
    room_mode: bool = False,
) -> str:
    outcome = run_cordis_tool(
        name,
        call,
        default_user=default_user,
        default_channel=default_channel,
        default_timezone=default_timezone,
        session=session,
        workspace=workspace,
        room_mode=room_mode,
    )
    if outcome.notice:
        return outcome.text + "\n" + outcome.notice
    return outcome.text


def is_cordis_tool(name: str) -> bool:
    return name.strip().lower() in CORDIS_TOOL_NAMES
