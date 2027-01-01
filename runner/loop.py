"""Per-request agent loop: reconstruct the trace, optionally complete, call modules.

NVIDIA-style: no long-lived agent object. Each request rebuilds messages from
traces (who engaged + history + context), POSTs chat/completions, appends the
turn. Tools/skills/A2A are Cordis modules listed here; scheduled jobs stay
under schedules/ and are --call'd when needed. plexd is out of this path.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
import time
import uuid
from dataclasses import replace
from typing import Any, Callable

from .attachments import render_user_content, vision_enabled
from .catalog import catalog_full_enabled, compact_catalog_rows, render_capability_instructions
from .compaction import build_compaction_frame, compact_mid_turn, resolve_context_window
from .cordis_tools import is_cordis_tool, receipt_for, run_cordis_tool
from .fence import FENCE_SYSTEM_NOTE, HarnessError, HarnessMessage, fence_untrusted, present_tool_result
from .delivery import ReactionDeltaSink, bind_delivery, emit_sideband
from .executor import execute_job, list_schedules
from .failover import FailoverPolicy, usage_limit
from .modules import (
    find_module,
    list_modules,
    openai_tool_name,
    openai_tools,
)
from .providers import CompletionRequest, CompletionResult, find_provider, get_provider, list_providers, normalize_usage
from .pre_pr import PRE_PR_NOTE
from .project_context import project_context_block
from .receipts import GROUNDING_NOTE, final_check_findings, format_receipt_context
from .retrieve import RETRIEVAL_NOTE, iter_refs, tool_history_block
from .search_report import SEARCH_NOTE
from .skills import skills_prompt_block
from .memory_rules import memory_rules_prompt_block
from .pinned import pinned_verbs_prompt_block
from .recall import recall_message, recall_prompt_line
from .router import classify_turn, is_pure_conversational
from .loop_governor import LoopGovernor


def _assemble(
    session: str,
    limit: int,
    *,
    include_prev_session: bool | None = None,
    session_events: list[Any] | None = None,
    room_mode: bool | None = None,
) -> list[dict[str, Any]]:
    try:
        from agents_traces.assemble import assemble_messages
    except ImportError:
        return []
    kwargs: dict[str, Any] = {"limit": limit}
    if include_prev_session is not None:
        try:
            params = inspect.signature(assemble_messages).parameters
        except (TypeError, ValueError):
            params = {}
        if "include_prev_session" in params:
            kwargs["include_prev_session"] = include_prev_session
    if room_mode is not None:
        try:
            params = inspect.signature(assemble_messages).parameters
        except (TypeError, ValueError):
            params = {}
        if "room_mode" in params:
            kwargs["room_mode"] = room_mode
    team = (os.environ.get("AGENTS_TEAM_CHAT", "").strip() == "1"
            and "speaker" in inspect.signature(assemble_messages).parameters)
    if team:
        kwargs["speaker"] = os.environ.get("AGENTS_PERSONA", "").strip() or "default"
    msgs = assemble_messages(session, **kwargs)
    if msgs and not team and os.environ.get("AGENTS_HISTORY_TOOLS", "1").strip().lower() not in ("0", "false", "no", "off"):
        try:
            events = session_events
            if events is None:
                from agents_traces.store import TraceStore

                events = TraceStore().get_events_for_session(session)
            tool_evts = [
                e for e in events
                if e.type == "tool_call" and e.result
            ]
            block = tool_history_block(tool_evts, session_id=session)
            if block:
                msgs.append({"role": "system", "content": block})
        except Exception:
            pass
    return msgs


def _record(
    session: str,
    role: str,
    content: str,
    channel: str,
    user: str,
    user_id: str = "",
    project: str = "",
    *,
    actor: dict[str, Any] | None = None,
    conversation: str = "",
    platform_message_id: str = "",
    delivery_kind: str = "",
    room_mode: bool = False,
    artifacts: list[dict[str, Any]] | None = None,
    question: dict | None = None,
    thinking: str = "",
    interrupted: str | bool = False,
    error: str = "",
) -> None:
    try:
        from agents_traces.assemble import record_message
    except ImportError:
        return
    try:
        from agents_traces.chat_events import record_chat_message
    except ImportError:
        record_chat_message = None  # type: ignore[assignment]
    extra: dict[str, Any] = {}
    if question:
        extra["question"] = question
    if isinstance(thinking, str) and thinking:
        extra["thinking"] = thinking
    if interrupted:
        extra["interrupted"] = interrupted
    if isinstance(error, str) and error:
        extra["error"] = error

    chat_params: set[str] = set()
    if record_chat_message is not None:
        try:
            chat_params = set(inspect.signature(record_chat_message).parameters)
        except (TypeError, ValueError):
            chat_params = set()
    use_chat = record_chat_message is not None and (
        actor or conversation or platform_message_id or delivery_kind or room_mode
    )
    if use_chat and extra and "metadata_extra" not in chat_params:
        use_chat = not any(key in extra for key in ("thinking", "interrupted", "error"))
    if use_chat:
        record_chat_message(
            session,
            role,
            content,
            actor=actor or {},
            conversation=conversation or None,
            platform=channel,
            platform_message_id=platform_message_id,
            delivery_kind=delivery_kind,
            room_mode=room_mode,
            channel=channel,
            user=user,
            user_id=user_id,
            project=project,
            binary_refs=list(artifacts or []) or None,
            producer="runner.loop",
            sync_scope=os.environ.get("AGENTS_TRACE_SYNC_SCOPE", "none"),
            # An agents-traces before metadata_extra keeps the message without the question.
            **({"metadata_extra": extra}
               if extra and "metadata_extra" in chat_params else {}),
        )
        return
    record_message(
        session,
        role,
        content,
        channel=channel,
        user=user,
        user_id=user_id,
        project=project,
        binary_refs=list(artifacts or []) or None,
        metadata_extra=extra or None,
    )


def _parse_actor_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("--actor-json must decode to an object")
    return {str(k): (str(v) if v is not None else "") for k, v in data.items()}


def _explicit_max_tool_rounds(args: argparse.Namespace) -> int | None:
    explicit = getattr(args, "max_tool_rounds", None)
    if explicit is not None:
        return max(1, int(explicit))
    raw_env = os.environ.get("AGENTS_MAX_TOOL_ROUNDS", "").strip()
    if raw_env:
        return max(1, int(raw_env))
    return None


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _room_mode(args: argparse.Namespace) -> bool:
    if bool(getattr(args, "room_mode", False)):
        return True
    return os.environ.get("AGENTS_ROOM_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


def _turn_actor(args: argparse.Namespace, resolved: Any, *, role: str) -> dict[str, str]:
    base = getattr(args, "actor", None) if isinstance(getattr(args, "actor", None), dict) else {}
    actor = {str(k): str(v) for k, v in base.items() if str(v).strip()}
    if role == "assistant":
        return {
            "kind": "agent",
            "provider": "klanker",
            "subject": str(getattr(args, "persona", "") or os.environ.get("AGENTS_PERSONA", "") or "default"),
        }
    actor.setdefault("kind", "user")
    if getattr(args, "channel", ""):
        actor.setdefault("provider", str(args.channel).strip().lower())
    if getattr(args, "user", ""):
        actor.setdefault("subject", str(args.user))
    canonical = str(getattr(getattr(resolved, "user", None), "id", "") or "")
    if canonical:
        actor.setdefault("user_id", canonical)
    # Local channels (web/repl/http) carry no real display name — the wire
    # echoes the raw user id. Stamp the canonical profile name so recorded
    # events render it instead of "USER". A display_name that differs from
    # the subject is provider-supplied (Telegram/Discord) and stays —
    # unless the resolved record's DID matches the profile DID, which is
    # the same-human proof: the canonical name wins there too.
    existing = actor.get("display_name", "")
    if not _room_mode(args) and (
        not existing
        or existing == actor.get("subject")
        or getattr(resolved.user, "did", "")
    ):
        try:
            from .user_profile import load_user_profile

            profile = load_user_profile()
        except Exception:  # noqa: BLE001
            profile = {}
        display = (profile.get("display") or "").strip()
        record_did = str(getattr(resolved.user, "did", "") or "")
        same_person = bool(record_did) and record_did == (profile.get("did") or "")
        if display and (not existing or existing == actor.get("subject") or same_person):
            actor["display_name"] = display
    return actor


def _speaker_label(actor: dict[str, Any] | None) -> str:
    a = actor if isinstance(actor, dict) else {}
    label = (
        str(a.get("display_name") or "")
        or str(a.get("server_nick") or "")
        or str(a.get("username") or "")
    )
    label = re.sub(r"[\x00-\x1f\x7f]+", " ", label)
    label = label.replace("<", "").replace(">", "").replace(":", " ")
    label = " ".join(label.split())[:40].strip()
    if not label:
        key = str(a.get("user_id") or a.get("did") or a.get("subject") or "unknown")
        label = "member-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:4]
    lowered = label.lower()
    leading = re.split(r"[\s-]+", lowered, maxsplit=1)[0]
    if leading in {"system", "assistant", "tool", "user", "klanker"}:
        label += "-member"
    return label


LOOP_TRAILER_MARKER = "---agents-loop-trailer---"
FAST_TIER_NOTE = (
    "Tools are available via list_catalog/call_job if genuinely needed; for simple "
    "conversation or greetings, reply directly in 1-2 sentences without calling tools.\n"
    "If a task truly requires action, call list_catalog first, then load_schema, then call_job."
)
AMBIENT_NOTE = (
    "This is ambient room chatter, not a direct prompt to you. Default to silence: reply with "
    "exactly <agents-silence/> and nothing else unless you are clearly the right voice to add "
    "something — a question you can actually answer, a request directed at you, or a take that "
    "genuinely lands. Greetings, banter between members, and statements need no reply. Silence "
    "is never rude here; an unneeded reply is noise.\n"
)
EXPRESSIVE_REACTION_NOTE = (
    "In chat rooms you may acknowledge with a platform reaction instead of text. "
    "To do so, include one machine-readable block "
    "<agents-reactions>[{\"emoji\":\"👍\"}]</agents-reactions> in the reply. "
    "Use unicode emoji or a platform shortcode. If the reaction is the whole response, emit no other text."
)
_REACTIONS_BLOCK_RE = re.compile(
    r"<agents-reactions>\s*(\[.*?\])\s*</agents-reactions>",
    re.IGNORECASE | re.DOTALL,
)
_REACTIONS_PER_TURN_CAP = 5


def _extract_reaction_directives(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Strip expressive reaction directives and return clean text + directives."""
    source = text or ""
    reactions: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for match in _REACTIONS_BLOCK_RE.finditer(source):
        try:
            raw = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(raw, list):
            continue
        valid = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            emoji = str(item.get("emoji") or "").strip()
            if not emoji:
                continue
            valid.append({
                "emoji": emoji,
                "target": str(item.get("target") or "trigger").strip() or "trigger",
            })
        if valid:
            reactions.extend(valid)
            spans.append(match.span())
    if not spans:
        return source.strip(), []
    pieces: list[str] = []
    pos = 0
    for first, last in spans:
        pieces.append(source[pos:first])
        pos = last
    pieces.append(source[pos:])
    return "".join(pieces).strip(), reactions[:_REACTIONS_PER_TURN_CAP]


def _read_steering_items(offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read complete JSONL steering rows appended after ``offset``."""
    path = os.environ.get("AGENTS_STEER_FILE", "").strip()
    if not path or not os.path.exists(path):
        return [], offset
    try:
        size = os.path.getsize(path)
        if offset > size:
            offset = 0
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return [], offset
    complete_len = data.rfind(b"\n") + 1
    if complete_len <= 0:
        return [], offset
    chunk = data[:complete_len]
    items: list[dict[str, Any]] = []
    for raw in chunk.splitlines():
        if not raw.strip():
            continue
        try:
            item = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or item.get("type") or "steering").strip().lower()
        if kind != "steering":
            continue
        text = str(item.get("text") or item.get("content") or "").strip()
        if not text:
            continue
        item["text"] = text
        items.append(item)
    return items, offset + complete_len


def _drain_steering(
    session: str,
    args: argparse.Namespace,
    resolved: Any,
    *,
    project: str,
    room_mode: bool,
    offset: int,
) -> tuple[list[dict[str, str]], int]:
    items, new_offset = _read_steering_items(offset)
    out: list[dict[str, str]] = []
    for item in items:
        base = _turn_actor(args, resolved, role="user")
        supplied = item.get("actor") if isinstance(item.get("actor"), dict) else {}
        clean_supplied = {str(k): str(v) for k, v in supplied.items() if str(v).strip()}
        supplied_subject = str(clean_supplied.get("subject") or "")
        cross_actor = bool(supplied_subject) and supplied_subject != str(base.get("subject") or "")
        if cross_actor:
            actor = dict(clean_supplied)
            actor.setdefault("kind", str(base.get("kind") or "user"))
            provider = str(base.get("provider") or getattr(args, "channel", "") or "")
            if provider:
                actor.setdefault("provider", provider)
        else:
            actor = {**base, **clean_supplied}
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        label = _speaker_label(actor)
        base_user_id = str(base.get("user_id") or getattr(resolved.user, "id", "") or "")
        record_user_id = str(actor.get("user_id") or "")
        if not record_user_id and (not supplied_subject or supplied_subject == str(base.get("subject") or "")):
            record_user_id = base_user_id
        _record(
            session,
            "user",
            text,
            args.channel,
            str(actor.get("subject") or args.user),
            record_user_id,
            project=project,
            actor=actor,
            conversation=args.conversation,
            delivery_kind="steering",
            room_mode=room_mode,
        )
        if room_mode:
            content = f"[Steering from {label}] {text}"
        else:
            content = f"[Steering] {text}"
        out.append({"role": "user", "content": content})
    return out, new_offset


def _interrupted() -> bool:
    """Relay dropped an interrupt marker at AGENTS_INTERRUPT_FILE."""
    path = os.environ.get("AGENTS_INTERRUPT_FILE", "")
    return bool(path) and os.path.exists(path)


def _emit_trailer(
    emit: Any,
    *,
    session: str,
    user_id: str,
    alias: str,
    mode: str,
    seal_digest: str = "",
    seal_error: str = "",
    response_flags: list[str] | None = None,
    clarify: dict[str, Any] | None = None,
    interrupted: bool = False,
    reactions: list[dict[str, Any]] | None = None,
    conversation: str = "",
    chat_target: str = "",
    artifacts: list[dict[str, Any]] | None = None,
) -> None:
    # Stream delivery used to return here, so /v1/stream never received session.
    _ = mode
    data = {"session": session, "user_id": user_id, "alias": alias}
    if interrupted:
        data["interrupted"] = True
    if seal_digest:
        data["seal"] = seal_digest
    elif seal_error:
        data["seal_error"] = seal_error
    if response_flags:
        data["response_flags"] = list(response_flags)
    if clarify:
        data["clarify"] = clarify
    if reactions:
        data["reactions"] = list(reactions)
    if artifacts:
        data["artifacts"] = list(artifacts)
    if conversation:
        data["conversation"] = conversation
    if chat_target:
        data["chat_target"] = chat_target
    trailer = json.dumps(data, ensure_ascii=False)
    print(f"{LOOP_TRAILER_MARKER}\n{trailer}", file=sys.stdout, flush=True)


def _seal_session(session: str) -> tuple[str, str]:
    """Return ``(digest, error)`` for the session's tool-call hash chain.

    Sealing needs the agents-traces audit API (``agents_traces.audit``).
    Releases without it (0.0.3 and older) still record traces, so report
    why there is no seal instead of dropping it silently.
    """
    try:
        from agents_traces.audit import events_to_records, seal_records
        from agents_traces.store import TraceStore
    except ImportError:
        return "", "agents-traces audit API unavailable (agents_traces.audit missing)"
    try:
        recs = events_to_records(TraceStore().get_events_for_session(session))
        links = seal_records(recs) if recs else []
    except Exception as e:
        return "", f"seal failed: {type(e).__name__}: {e}"
    if not links:
        return "", "no tool calls to seal"
    return links[-1].digest, ""


def _record_tool(
    session: str,
    tool: str,
    args: Any,
    result: Any,
    status: str = "ok",
    *,
    duration_ms: float | None = None,
    error: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    if not session:
        return
    try:
        from agents_traces.models import TraceEvent
        from agents_traces.store import TraceStore

        parsed_args = args
        if isinstance(args, str):
            try:
                parsed_args = json.loads(args)
            except Exception:
                parsed_args = {"raw": args}
        elif not isinstance(args, dict):
            parsed_args = {"raw": args}

        event = TraceEvent(
            session=session,
            type="tool_call",
            tool=tool,
            args=parsed_args,
            result=result,
            duration_ms=duration_ms,
            status=status,
            error=error,
            metadata=dict(metadata) if metadata else None,
        )
        TraceStore().append(event)
    except Exception:
        pass


def _record_route_decision(session: str, metadata: dict[str, Any]) -> None:
    if not session:
        return
    try:
        from agents_traces.models import TraceEvent
        from agents_traces.store import TraceStore

        TraceStore().append(
            TraceEvent(
                session=session,
                type="route.decided",
                status="ok",
                metadata=dict(metadata),
                producer="runner.loop",
                sync_scope=os.environ.get("AGENTS_TRACE_SYNC_SCOPE", "none"),
            )
        )
    except Exception:
        pass


_TURN_TOKEN_SPEND: list[int] = [0]


def _record_llm_usage(
    session: str,
    usage: dict[str, Any] | None,
    *,
    model: str = "",
    duration_ms: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    if not isinstance(usage, dict):
        return
    eff_model = str(usage.get("model") or model or "")
    tokens_in = int(usage.get("tokens_in") or 0)
    tokens_out = int(usage.get("tokens_out") or 0)
    _TURN_TOKEN_SPEND[0] += tokens_in + tokens_out
    est_cost = usage.get("est_cost_usd")
    emit_sideband(
        "usage",
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        est_cost_usd=est_cost,
        model=eff_model,
    )
    if not session:
        return
    try:
        from agents_traces.models import TraceEvent
        from agents_traces.store import TraceStore

        event = TraceEvent(
            session=session,
            type="llm_call",
            model=eff_model or None,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=est_cost,
            duration_ms=duration_ms,
            metadata=dict(metadata) if metadata else None,
        )
        TraceStore().append(event)
    except Exception:
        pass


def _record_compaction(session: str, frame: dict[str, Any]) -> None:
    if not session:
        return
    try:
        from agents_traces.models import TraceEvent
        from agents_traces.store import TraceStore

        TraceStore().append(
            TraceEvent(
                session=session,
                type="compaction",
                metadata=dict(frame),
            )
        )
    except Exception:
        pass


def _catalog_modules_for_prompt(workspace=None, channel: str = "", room_mode: bool = False) -> list[dict[str, Any]]:
    from .orchestrator import filter_orchestrator_modules
    from .toolsets import filter_modules, filter_room_modules

    return filter_orchestrator_modules(
        filter_room_modules(
            filter_modules(
                list_modules(workspace=workspace), channel=channel, workspace=workspace
            ),
            room_mode=room_mode,
        )
    )


def _augment_system(
    system: str,
    project: str = "",
    workspace=None,
    channel: str = "",
    turn_tier: str = "agent",
    allow_reactions: bool = False,
    room_mode: bool = False,
    include_modules: bool = True,
    ambient: bool = False,
    ws_shared: bool = False,
    speaker_profile: "dict[str, str] | None" = None,
) -> str:
    chunks = [system.strip()] if system and system.strip() else []
    from .orchestrator import prompt_note as orchestrator_prompt_note
    from .orchestrator import shared_note, team_note

    chunks.extend(note for note in (orchestrator_prompt_note(), team_note(), shared_note()) if note)
    chunks.append(FENCE_SYSTEM_NOTE)
    chunks.append(RETRIEVAL_NOTE)
    chunks.append(SEARCH_NOTE)
    chunks.append(PRE_PR_NOTE)
    chunks.append(GROUNDING_NOTE)
    if allow_reactions:
        chunks.append(EXPRESSIVE_REACTION_NOTE)
    if ambient:
        chunks.append(AMBIENT_NOTE)
    if not room_mode:
        rules = memory_rules_prompt_block(project, workspace=workspace)
        if rules:
            chunks.append(rules)
    if (ws_shared or room_mode) and speaker_profile:
        from .user_profile import format_speaker_profile_block

        speaker_block = format_speaker_profile_block(speaker_profile)
        if speaker_block:
            chunks.append(speaker_block)
    fast = turn_tier == "fast"
    if fast:
        chunks.append(FAST_TIER_NOTE)
    else:
        block = skills_prompt_block(workspace)
        if block:
            chunks.append(block)
        if include_modules:
            capability_instructions = render_capability_instructions(
                _catalog_modules_for_prompt(workspace=workspace, channel=channel, room_mode=room_mode)
            )
            if capability_instructions:
                chunks.append(capability_instructions)
        pinned = pinned_verbs_prompt_block(workspace=workspace, channel=channel, room_mode=room_mode)
        if pinned:
            chunks.append(pinned)
    line = recall_prompt_line(workspace)
    if line:
        chunks.append(line)
    project_block = ""
    if not fast:
        try:
            project_block = project_context_block(workspace)
        except Exception:
            project_block = ""
    if project_block:
        chunks.append(project_block)
    return "\n\n".join(chunks)


def _tool_source(name: str, raw_args: Any) -> str:
    if name != "call_job":
        return name or "tool"
    payload: Any = raw_args
    if isinstance(payload, str):
        try:
            payload = json.loads(payload) if payload.strip() else {}
        except json.JSONDecodeError:
            return name
    if isinstance(payload, dict):
        mod_name = str(payload.get("name") or "").strip()
        if mod_name:
            return mod_name
    return name or "tool"


def _tool_call_mutates(name: str, args_str: str) -> bool:
    """Mutator check for in-turn loop protection.

    A resolved module uses its metadata. An unresolved ``call_job`` is mutating.
    Argument text is not scanned for words like ``write`` or ``delete``.
    """
    if name != "call_job":
        return False
    mod_name = ""
    try:
        parsed = json.loads(args_str) if args_str else {}
    except json.JSONDecodeError:
        parsed = {}
    if isinstance(parsed, dict):
        mod_name = str(parsed.get("name") or "")
    if mod_name:
        mod = find_module(mod_name)
        if mod is not None:
            from .approval import call_is_mutator
            from .helpjson import with_discovered_commands

            inner = parsed.get("arguments") if isinstance(parsed, dict) else {}
            return call_is_mutator(with_discovered_commands(mod), inner)
    return True


def _replay_snippet(text: str, limit: int = 500) -> str:
    """Keep a trailing ref visible when a repeated read is shortened."""
    if len(text) <= limit:
        return text
    refs = iter_refs(text)
    if not refs:
        return text[:limit]
    ref = refs[-1]
    if len(ref) >= limit:
        return ref[:limit]
    head = text[: max(0, limit - len(ref) - 1)]
    return head + "\n" + ref


class ToolRoundMessages(list[dict[str, Any]]):
    """Tool messages plus loop-local outcome metadata for the governor."""

    def __init__(self) -> None:
        super().__init__()
        self.round_status: list[dict[str, bool]] = []


def _run_tool_calls(
    calls: list[Any],
    *,
    session: str = "",
    default_user: str = "",
    default_channel: str = "",
    default_timezone: str = "",
    on_status: Callable[[str], None] | None = None,
    turn_cache: dict[tuple[str, str], tuple[str, str]] | None = None,
    receipts: list[dict[str, Any]] | None = None,
    clarifies: list[dict[str, Any]] | None = None,
    workspace: Any = None,
    events: list[dict[str, Any]] | None = None,
    room_mode: bool = False,
    artifacts: list[dict[str, Any]] | None = None,
    run: str = "",
    tool_sequence: list[str] | None = None,
    first_action_at: list[float | None] | None = None,
    succeeded_tools: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Route tool_calls through the Cordis tools (closed carrier) with loop
    protection, trace recording, and concurrent execution for independent
    read-only batches."""
    from concurrent.futures import ThreadPoolExecutor

    messages = ToolRoundMessages()
    batch: list[dict[str, Any]] = []

    parsed: list[dict[str, Any]] = []
    for i, call in enumerate(calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = str(fn.get("name") or call.get("name") or "").strip()
        call_id = str(call.get("id") or f"call_{i}")
        raw_args = fn.get("arguments") or {}
        args_str = ""
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, sort_keys=True)
        elif isinstance(raw_args, str):
            args_str = raw_args.strip()
        cordis = is_cordis_tool(name)
        mutator = _tool_call_mutates(name, args_str) if cordis else True
        parsed.append({
            "call": call,
            "name": name,
            "call_id": call_id,
            "raw_args": raw_args,
            "args_str": args_str,
            "cordis": cordis,
            "mutator": mutator,
            "source": _tool_source(name, raw_args) if cordis else name,
        })
    if parsed:
        if tool_sequence is not None:
            tool_sequence.extend(str(item["name"] or "tool") for item in parsed)
        if first_action_at is not None and first_action_at[0] is None:
            first_action_at[0] = time.perf_counter()

    def _emit_start(item: dict[str, Any]) -> None:
        raw_args = item["raw_args"]
        name = item["name"]
        if on_status:
            args_hint = ""
            if isinstance(raw_args, dict):
                args_hint = str(raw_args.get("name") or raw_args.get("command") or "")
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    p = json.loads(raw_args)
                    if isinstance(p, dict):
                        args_hint = str(p.get("name") or p.get("command") or "")
                except Exception:
                    pass
            label = f"{name} ({args_hint[:30]})" if args_hint else name
            on_status(f"running {label}...")
        emit_sideband("tool_start", id=item["call_id"], tool=name, args_preview=str(raw_args)[:300])

    def _exec_item(item: dict[str, Any]) -> tuple[Any, float]:
        t0 = time.perf_counter()
        outcome = run_cordis_tool(
            item["name"],
            item["call"],
            default_user=default_user,
            default_channel=default_channel,
            default_timezone=default_timezone,
            session=session,
            workspace=workspace,
            room_mode=room_mode,
            run=run,
        )
        return outcome, round((time.perf_counter() - t0) * 1000.0, 1)

    def _finalize_item(
        item: dict[str, Any],
        *,
        content: Any,
        notice: str,
        outcome_ok: bool,
        artifact_refs: list[dict[str, Any]],
        duration_ms: float,
        cache_hit: bool = False,
    ) -> None:
        name = item["name"]
        call_id = item["call_id"]
        raw_args = item["raw_args"]
        ok = outcome_ok and not str(content).startswith("refused")
        recorded = content if not notice else notice + "\n" + content
        err_str = None if ok else str(content)[:200]
        for artifact_ref in artifact_refs:
            emit_sideband("artifact", id=call_id, tool=name, artifact=artifact_ref)
        emit_sideband(
            "tool_end",
            id=call_id,
            tool=name,
            ok=ok,
            duration_ms=duration_ms,
            result_preview=str(recorded)[:400],
            error=err_str,
            **({"artifacts": artifact_refs} if artifact_refs else {}),
        )
        _record_tool(
            session=session,
            tool=name,
            args=raw_args,
            result=recorded,
            status="ok" if ok else "error",
            duration_ms=duration_ms,
            error=err_str,
            metadata={"artifacts": artifact_refs} if artifact_refs else None,
        )
        presented = present_tool_result(item["source"], content)
        if notice:
            presented = presented + "\n" + notice
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": presented,
            }
        )
        messages.round_status.append({"ok": ok, "cache_hit": cache_hit})

    def _consume_outcome(item: dict[str, Any], outcome: Any, duration_ms: float) -> None:
        content = outcome.text
        notice = outcome.notice
        outcome_ok = bool(getattr(outcome, "success", True))
        artifact_refs = [dict(row) for row in (getattr(outcome, "artifacts", []) or []) if isinstance(row, dict)]
        if artifact_refs and artifacts is not None:
            artifacts.extend(artifact_refs)
        if outcome.clarify and clarifies is not None:
            clarifies.append(outcome.clarify)
        if succeeded_tools is not None and outcome_ok and not str(content).startswith("refused"):
            succeeded_name = str(outcome.tool or item["source"] or item["name"] or "").strip()
            if succeeded_name and succeeded_name not in succeeded_tools:
                succeeded_tools.append(succeeded_name)
        receipt = receipt_for(outcome)
        if receipt is not None:
            batch.append(receipt)
            if receipts is not None:
                receipts.append(receipt)
        if events is not None and outcome.mutating:
            if outcome.success:
                events.append({"kind": "mutation_success", "tool": outcome.tool})
            elif not str(content).startswith("Denied:"):
                events.append(
                    {
                        "kind": "mutation_failure",
                        "tool": outcome.tool,
                        "error": str(content)[:160],
                    }
                )
        if turn_cache is not None:
            if item["mutator"]:
                turn_cache.clear()
            else:
                turn_cache[(item["name"], item["args_str"])] = (content, notice)
        _finalize_item(
            item,
            content=content,
            notice=notice,
            outcome_ok=outcome_ok,
            artifact_refs=artifact_refs,
            duration_ms=duration_ms,
        )

    idx = 0
    while idx < len(parsed):
        # Collect contiguous runs of distinct, uncached read-only Cordis calls
        # so multi-file reads/greps execute concurrently with deterministic order.
        run_items: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        j = idx
        while j < len(parsed):
            cand = parsed[j]
            key = (cand["name"], cand["args_str"])
            if (
                not cand["cordis"]
                or cand["mutator"]
                or key in seen_keys
                or (turn_cache is not None and key in turn_cache)
            ):
                break
            seen_keys.add(key)
            run_items.append(cand)
            j += 1

        if len(run_items) >= 2:
            for item in run_items:
                _emit_start(item)
            with ThreadPoolExecutor(max_workers=min(4, len(run_items))) as pool:
                results = list(pool.map(_exec_item, run_items))
            for item, (outcome, duration_ms) in zip(run_items, results):
                _consume_outcome(item, outcome, duration_ms)
            idx = j
            continue

        item = parsed[idx]
        idx += 1
        _emit_start(item)
        t0 = time.perf_counter()
        if item["cordis"]:
            call_key = (item["name"], item["args_str"])
            if turn_cache is not None and not item["mutator"] and call_key in turn_cache:
                prev_out, prev_notice = turn_cache[call_key]
                replay = fence_untrusted(item["source"], _replay_snippet(prev_out))
                if prev_notice:
                    replay = replay + "\n" + prev_notice
                content = HarnessMessage(
                    f"[Notice: '{item['name']}' was already called with identical arguments earlier in this turn. "
                    "State has not changed. Previous output:] "
                    + replay
                )
                _finalize_item(
                    item,
                    content=content,
                    notice="",
                    outcome_ok=True,
                    artifact_refs=[],
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    cache_hit=True,
                )
            else:
                outcome, duration_ms = _exec_item(item)
                _consume_outcome(item, outcome, duration_ms)
        else:
            _finalize_item(
                item,
                content=HarnessError(f"refused: unknown tool {item['name']} (use call_job with a catalog name)"),
                notice="",
                outcome_ok=False,
                artifact_refs=[],
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
    if batch:
        messages.append({"role": "user", "content": format_receipt_context(batch)})
    return messages


def _unrepaired_mutation_failures(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Failed mutating calls with no later success of the same tool this turn.

    Module-level matching, not argument-level: a corrected retry almost
    never repeats the failed arguments exactly, and the op-type is the
    intent the model is responsible for. A success only repairs failures
    that came before it — order in the events list is execution order."""
    out: list[dict[str, Any]] = []
    for i, ev in enumerate(events):
        if ev.get("kind") != "mutation_failure":
            continue
        repaired = any(
            later.get("kind") == "mutation_success" and later.get("tool") == ev.get("tool")
            for later in events[i + 1 :]
        )
        if not repaired:
            out.append(ev)
    return out


_REPAIR_NOTICE_CAP = 3
_POST_RESPONSE_STEER_CAP = 2


def _merge_followup_reply(prior_text: str, followup_text: str) -> str:
    prior_text = (prior_text or "").strip()
    followup_text = (followup_text or "").strip()
    if not prior_text:
        return followup_text
    if not followup_text:
        return prior_text
    prior_substantial = len(prior_text) >= 240
    addendum_markers = (
        "die antwort oben",
        "the answer above",
        "as noted above",
        "above answer",
        "oben genannte",
        "wie oben",
        "antwort weiter oben",
    )
    lower_follow = followup_text.lower()
    is_addendum_ref = any(marker in lower_follow for marker in addendum_markers)
    is_short_fragment = (
        prior_substantial
        and len(followup_text) < int(len(prior_text) * 0.5)
        and prior_text[:80].lower() not in lower_follow
    )
    if (prior_substantial and is_addendum_ref and len(followup_text) < int(len(prior_text) * 0.6)) or is_short_fragment:
        return f"{prior_text}\n\n---\n\n{followup_text}"
    return followup_text


def _repair_notice(failures: list[dict[str, Any]], succeeded_tools: list[str] | None = None) -> str:
    lines = [
        "[System Notice: {} mutating tool call(s) FAILED this turn and were not corrected:".format(
            len(failures)
        )
    ]
    for ev in failures[:_REPAIR_NOTICE_CAP]:
        lines.append("- {}: {}".format(ev.get("tool") or "?", ev.get("error") or "unknown error"))
    lines.append(
        "Do not report these actions as successful or completed. Either retry with "
        "corrected arguments, or inform the user exactly what failed and what did not happen."
    )
    succeeded: list[str] = []
    for tool in succeeded_tools or []:
        name = str(tool or "").strip()
        if name and name not in succeeded:
            succeeded.append(name)
    if succeeded:
        lines.append(
            "Other tool calls in this turn SUCCEEDED ("
            + ", ".join(succeeded[:8])
            + "). Do NOT contradict or discard data returned by those successful calls."
        )
    lines.append(
        "IMPORTANT: Your next message REPLACES your previous draft as the ONLY reply shown to the user. "
        "Return the COMPLETE standalone answer preserving all verified results from successful tools "
        "while disclosing only the specific failure(s) above.]"
    )
    return "\n".join(lines)


_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_FUNC = re.compile(
    r"<tool_call>\s*<function=([A-Za-z0-9_.\-]+)>\s*(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_TOOL_PARAM = re.compile(
    r"<parameter=([A-Za-z0-9_.\-]+)>(.*?)</parameter>",
    re.DOTALL,
)
_TOOL_FENCE = re.compile(
    r"```(?:json|tool)?\s*(\{.*?\})\s*```",
    re.DOTALL,
)
_TOOL_CALL_COLON = re.compile(
    r"<\|?tool_call>\s*call:([A-Za-z0-9_.\-]+)\s*(\{.*?\})\s*<tool_call\|?>",
    re.DOTALL,
)
_TOOL_COLON_KEY = re.compile(r"([{,]\s*)([A-Za-z_][\w.]*)\s*:")


def _json_tool_call(blob: str, call_id: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("name") or "").strip()
    args = obj.get("arguments") if "arguments" in obj else obj.get("parameters")
    if not name:
        return None
    if args is None:
        args = {}
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def _func_tool_call(name: str, body: str, call_id: str) -> dict[str, Any] | None:
    """qwen heretic variant: <function=NAME><parameter=K>V</parameter>…"""
    name = name.strip()
    if not name:
        return None
    args: dict[str, str] = {}
    for m in _TOOL_PARAM.finditer(body):
        key = m.group(1).strip()
        if key:
            args[key] = m.group(2).strip()
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _colon_tool_call(name: str, body: str, call_id: str) -> dict[str, Any] | None:
    """call:NAME{args} variant — bare keys and <|"|> quote escapes tolerated."""
    name = name.strip()
    if not name:
        return None
    cleaned = body.replace('<|"|>', '"').replace("<|'>", "'")
    try:
        args = json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            args = json.loads(_TOOL_COLON_KEY.sub(r'\1"\2":', cleaned))
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    if is_cordis_tool(name):
        fn_name, fn_args = name, args
    else:
        fn_name, fn_args = "call_job", {"name": name, "arguments": args}
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
    }


def _parse_text_tool_calls(text: str) -> tuple[list[dict[str, Any]] | None, str]:
    """Local models sometimes emit a tool call as XML/JSON in content."""
    if not text:
        return None, text
    calls: list[dict[str, Any]] = []
    rest = text
    # Collect every <tool_call> block — JSON body, <function=…> body, or
    # call:NAME{args} body — in document order; leftover prose stays in text.
    while True:
        m_json = _TOOL_TAG.search(rest)
        m_func = _TOOL_FUNC.search(rest)
        m_colon = _TOOL_CALL_COLON.search(rest)
        match = min((m for m in (m_json, m_func, m_colon) if m), key=lambda m: m.start(), default=None)
        if match is None:
            break
        if match is m_func:
            parsed = _func_tool_call(match.group(1), match.group(2), f"text_{len(calls)+1}")
        elif match is m_colon:
            parsed = _colon_tool_call(match.group(1), match.group(2), f"text_{len(calls)+1}")
        else:
            parsed = _json_tool_call(match.group(1), f"text_{len(calls)+1}")
        rest = (rest[: match.start()] + rest[match.end() :]).strip()
        if parsed is not None:
            calls.append(parsed)
    if calls:
        return calls, rest
    match = _TOOL_FENCE.search(rest)
    if not match:
        return None, text
    parsed = _json_tool_call(match.group(1), "text_1")
    if parsed is None:
        return None, text
    rest = (rest[: match.start()] + rest[match.end() :]).strip()
    return [parsed], rest


def _coerce_tool_calls(result: CompletionResult) -> CompletionResult:
    if result.tool_calls:
        return result
    parsed, rest = _parse_text_tool_calls(result.text or "")
    if not parsed:
        return result
    result.tool_calls = parsed
    result.text = rest
    return result


def _skills_for_prompt(
    workspace=None,
    channel: str = "",
    *,
    compact: bool = False,
    room_mode: bool = False,
) -> list[tuple[str, str]]:
    modules = _catalog_modules_for_prompt(
        workspace=workspace, channel=channel, room_mode=room_mode
    )
    if compact and not catalog_full_enabled():
        return compact_catalog_rows(modules)
    rows = []
    for m in modules:
        summary = str(m.get("rests_on") or m.get("verb") or "")
        rows.append((str(m["name"]), summary))
    return rows


def build_payload(
    session: str,
    user_message: str,
    *,
    limit: int = 24,
    system: str = "",
    include_modules: bool = True,
    user_id: str = "",
    user_display: str = "",
    work: str = "",
    project: str = "",
    timezone_name: str = "",
    aliases: list[str] | None = None,
    start_date: str = "",
    include_clock: bool = True,
    attachments: list[str] | None = None,
    vision: bool = False,
    workspace=None,
    channel: str = "",
    turn_tier: str = "agent",
    session_events: list[Any] | None = None,
    room_mode: bool = False,
    speaker_label: str = "",
    allow_reactions: bool = False,
    ambient: bool = False,
    ws_shared: bool = False,
    speaker_profile: "dict[str, str] | None" = None,
    persona_id: str = "",
) -> list[dict[str, Any]]:
    """system (cached) → history → clock → new user turn.

    Clock is last-before-user so it cannot invalidate the system prefix.
    """
    system = _augment_system(
        system,
        project=project,
        workspace=workspace,
        channel=channel,
        turn_tier=turn_tier,
        allow_reactions=allow_reactions,
        room_mode=room_mode,
        include_modules=include_modules,
        ambient=ambient,
        ws_shared=ws_shared,
        speaker_profile=speaker_profile,
    )
    user_content = render_user_content(user_message, attachments, vision=vision)
    if room_mode and speaker_label and user_content:
        if isinstance(user_content, str):
            user_content = f"{speaker_label}: {user_content}"
        elif isinstance(user_content, list):
            user_content = [dict(part) if isinstance(part, dict) else part for part in user_content]
            for part in user_content:
                if isinstance(part, dict) and part.get("type") == "text":
                    part["text"] = f"{speaker_label}: {part.get('text') or ''}"
                    break
    persona_digest = ""
    if persona_id:
        try:
            from .persona_digest import build_cross_persona_digest

            persona_digest = build_cross_persona_digest(workspace, persona_id)
        except Exception:
            persona_digest = ""
    assemble_kwargs: dict[str, Any] = {}
    if room_mode:
        assemble_kwargs["room_mode"] = True
    if turn_tier == "fast":
        assemble_kwargs["include_prev_session"] = False
    if session_events is not None:
        assemble_kwargs["session_events"] = session_events
    try:
        from agents_traces.prompt import PromptParts, clock_message, system_messages
    except ImportError:
        from xml.sax.saxutils import escape

        def _xml(value: Any) -> str:
            return escape(str(value or ""), {'"': "&quot;", "'": "&apos;"})

        messages: list[dict[str, Any]] = []
        sess_attr = f'id="{_xml(session)}"'
        if start_date:
            sess_attr += f' start_date="{_xml(start_date)}"'
        messages.append(
            {
                "role": "system",
                "content": (
                    "<system_prompt>\n"
                    f"  <instructions>\n    <text>{_xml(system)}</text>\n  </instructions>\n"
                    f"  <runtime_context>\n    <session {sess_attr}/>\n  </runtime_context>\n"
                    "</system_prompt>"
                ),
            }
        )
        messages.extend(_assemble(session, limit=limit, **assemble_kwargs))
        if include_clock:
            from datetime import datetime, timezone as utc_tz
            from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

            now = datetime.now(utc_tz.utc)
            if timezone_name:
                try:
                    now = now.astimezone(ZoneInfo(timezone_name))
                except ZoneInfoNotFoundError:
                    pass
            weekday = now.strftime("%A")
            stamp = now.isoformat(timespec="seconds")
            messages.append(
                {"role": "system", "content": f"<clock>{weekday} {stamp}</clock>"}
            )
        notes = recall_message(user_message, workspace=workspace, project=project, room_mode=room_mode)
        if notes:
            messages.append({"role": "system", "content": notes})
        if persona_digest:
            messages.append({"role": "system", "content": persona_digest})
        if user_content:
            messages.append({"role": "user", "content": user_content})
        return messages

    skills: list[tuple[str, str]] = []
    if include_modules and turn_tier != "fast":
        skills = _skills_for_prompt(
            workspace,
            channel=channel,
            compact=turn_tier in ("agent", "deep"),
            room_mode=room_mode,
        )
    parts = PromptParts(
        instructions=system,
        skills=skills,
        user_id=user_id,
        user_display=user_display,
        work=work,
        project=project,
        timezone=timezone_name,
        aliases=list(aliases or []),
        session_id=session,
        start_date=start_date,
    )
    messages: list[dict[str, Any]] = list(
        system_messages(parts, template=_prompt_template(workspace)))
    messages.extend(_assemble(session, limit=limit, **assemble_kwargs))
    if include_clock:
        messages.append(clock_message(timezone_name=timezone_name))
    notes = recall_message(user_message, workspace=workspace, project=project, room_mode=room_mode)
    if notes:
        messages.append({"role": "system", "content": notes})
    if persona_digest:
        messages.append({"role": "system", "content": persona_digest})
    if user_content:
        messages.append({"role": "user", "content": user_content})
    return messages


def _prompt_template(workspace) -> str:
    """Workspace frame override: ``<ws>/prompts/system_prompt.txt`` wins,
    then ``AGENTS_PROMPT_TEMPLATE_FILE``, then inline
    ``AGENTS_PROMPT_TEMPLATE``. Empty means the built-in layout."""
    if workspace is not None:
        try:
            from pathlib import Path

            p = Path(workspace.dir) / "prompts" / "system_prompt.txt"
            if p.is_file():
                return p.read_text(encoding="utf-8")
        except Exception:
            pass
    path = os.environ.get("AGENTS_PROMPT_TEMPLATE_FILE", "").strip()
    if path:
        try:
            from pathlib import Path

            return Path(path).read_text(encoding="utf-8")
        except OSError:
            pass
    return os.environ.get("AGENTS_PROMPT_TEMPLATE", "")


def _legacy_detached_session(session: str) -> bool:
    """A session id starting with ``routine:`` stays detached for older callers."""
    return (session or "").strip().lower().startswith("routine:")


def _turn_is_detached(args: argparse.Namespace) -> bool:
    """This turn uses its session without replacing the person's active session."""
    if bool(getattr(args, "detached_session", False)):
        return True
    return _legacy_detached_session(getattr(args, "session", None) or "")


def _alias_id(channel: str, user: str) -> str:
    try:
        from agents_traces.identity import alias_id
    except ImportError:
        ch = (channel or "local").strip().lower().replace(" ", "-")
        return f"{ch}:{str(user).strip()}"
    return alias_id(channel, user)


def _lookup_person(ident: Any, *, channel: str, user: str, user_id: str) -> Any:
    person = None
    if user_id and hasattr(ident, "get_user"):
        person = ident.get_user(user_id)
    if person is None and channel and str(user).strip() and hasattr(ident, "find_by_alias"):
        person = ident.find_by_alias(_alias_id(channel, user))
    return person


def _prior_chat_session(ident: Any, *, channel: str, user: str, user_id: str) -> str:
    person = _lookup_person(ident, channel=channel, user=user, user_id=user_id)
    if person is None:
        return ""
    active = str(getattr(person, "active_session", "") or "")
    if _legacy_detached_session(active):
        return ""
    return active


def _restore_chat_session(
    ident: Any,
    *,
    user_id: str,
    explicit_session: str,
    prior_active: str,
    force: bool,
) -> None:
    if not hasattr(ident, "get_user"):
        return
    person = ident.get_user(user_id)
    if person is None:
        return
    current = str(getattr(person, "active_session", "") or "")
    if not force and current != explicit_session and not _legacy_detached_session(current):
        return
    person.active_session = prior_active
    ident.save()


def resolve_identity_store(ident: Any, args: argparse.Namespace) -> Any:
    """Resolve a turn. A detached session is not left as the active session.

    ``--detached-session`` runs in the given session and then restores the
    previous active session. A session id that starts with ``routine:`` does
    the same without the flag.

    agents-traces ``IdentityStore.resolve`` sets ``active_session`` for every
    explicit session. This restores the previous chat session after that write.
    """
    explicit = (getattr(args, "session", None) or "").strip()
    detached = _turn_is_detached(args)
    prior = ""
    if detached:
        prior = _prior_chat_session(
            ident,
            channel=getattr(args, "channel", "") or "",
            user=getattr(args, "user", "") or "",
            user_id=getattr(args, "user_id", "") or "",
        )
    resolve_kwargs: dict[str, Any] = {
        "channel": args.channel,
        "user": args.user,
        "user_id": args.user_id,
        "session": args.session or "",
        "new_session": args.new_session,
        "project": args.project,
        "legacy_exists": _session_has_events(),
    }
    conversation = str(getattr(args, "conversation", "") or "")
    if conversation:
        try:
            params = inspect.signature(ident.resolve).parameters
        except (TypeError, ValueError):
            params = {}
        if "conversation" in params:
            resolve_kwargs["conversation"] = conversation
    resolved = ident.resolve(**resolve_kwargs)
    if detached:
        try:
            _restore_chat_session(
                ident,
                user_id=str(getattr(resolved.user, "id", "") or ""),
                explicit_session=explicit,
                prior_active=prior,
                force=bool(getattr(args, "detached_session", False)),
            )
        except Exception as exc:
            print(f"[!] detached session left active: {exc}", file=sys.stderr)
    return resolved


def _session_has_events():
    try:
        from agents_traces.identity import session_has_events
    except ImportError:
        return None
    return session_has_events


def _resolve_identity(args: argparse.Namespace):
    try:
        from agents_traces.identity import IdentityStore
    except ImportError:
        from types import SimpleNamespace

        uid = (args.user_id or args.user or "").strip()
        sid = (args.session or "").strip()
        if not sid:
            sid = "ses_" + uuid.uuid4().hex[:12]
        alias = f"{args.channel}:{args.user}" if args.user else ""
        return SimpleNamespace(
            alias=alias,
            user=SimpleNamespace(
                id=uid,
                display="",
                work="",
                project="",
                timezone="",
                aliases=[],
            ),
            session=SimpleNamespace(id=sid, start_date=""),
        )

    return resolve_identity_store(IdentityStore(), args)


def _session_events(session: str) -> list[Any]:
    if not session:
        return []
    try:
        from agents_traces.store import TraceStore

        return list(TraceStore().get_events_for_session(session))
    except Exception:
        return []


def _history_has_tools(
    session: str,
    *,
    limit: int = 24,
    events: list[Any] | None = None,
) -> bool:
    """Whether the recent reconstructed session tail already contains tool work."""
    if not session:
        return False
    if events is None:
        events = _session_events(session)
    tail = events[-max(12, int(limit or 24) * 2) :]
    return any(getattr(event, "type", "") == "tool_call" for event in tail)


def _failure_text(exc: Exception, message: str, partial: str = "") -> str:
    """What the chat shows for a failed turn. A used-up quota is an event of
    its own, so the client can offer to go on when it is back."""
    resets_at = usage_limit(exc)
    if resets_at is None:
        return partial or f"Turn failed: {message}"
    said = re.search(r'"message":\s*"((?:[^"\\]|\\.)+)"', message)
    emit_sideband("usage_limit", text=(said.group(1) if said else message)[:300], resets_at=resets_at)
    return partial


def _reasoning_extra(level: str) -> dict[str, Any]:
    """Per-turn reasoning override for provider request bodies.

    ``auto`` intentionally returns no key so the provider manifest keeps its
    existing behavior byte-for-byte. Explicit levels always win over it.
    """
    token = str(level or "auto").strip().lower()
    if token == "off":
        return {"reasoning": {"enabled": False}}
    if token in ("low", "medium", "high"):
        return {"reasoning": {"enabled": True, "effort": token}}
    return {}


_CUT_OFF_NOTICE = (
    "Your last message reached the output limit and was cut off there. Tool calls in it did not run. "
    "Text: go on exactly where it stopped, without repeating. "
    "Files: write them in several smaller calls."
)
_CUT_OFF_MAX = 3


def _complete_once(
    provider: Any,
    req: CompletionRequest,
    *,
    session: str = "",
    metadata: dict[str, Any] | None = None,
) -> CompletionResult:
    """One whole answer. A cut-off one is continued, never taken as finished."""
    result = _complete_part(provider, req, session=session, metadata=metadata)
    text = ""
    for _more in range(_CUT_OFF_MAX):
        raw = getattr(result, "raw", None)
        if not isinstance(raw, dict) or raw.get("finish_reason") != "length" or "max_tokens" in (req.extra or {}):
            break
        # Some models put a tool call into the text; a cut one is noise.
        part = (result.text or "").split("<\uff5c", 1)[0]
        text += part
        if req.on_status:
            req.on_status("the answer was cut off, continuing...")
        req = replace(req, messages=[
            *req.messages,
            {"role": "assistant", "content": part or "(cut off)"},
            {"role": "user", "content": _CUT_OFF_NOTICE},
        ])
        result = _complete_part(provider, req, session=session, metadata=metadata)
    if text:
        result.text = (text + (result.text or "")).strip()
    return result


def _complete_part(
    provider: Any,
    req: CompletionRequest,
    *,
    session: str = "",
    metadata: dict[str, Any] | None = None,
) -> CompletionResult:
    t0 = time.perf_counter()
    failover_configured = bool(os.environ.get("AGENTS_FALLBACK_PROVIDERS", "").strip())
    failover_enabled = _env_truthy("AGENTS_FAILOVER") or failover_configured

    def failover_event(event_type: str, **fields: Any) -> None:
        if session:
            fields.setdefault("session", session)
        emit_sideband(event_type, **fields)

    policy = FailoverPolicy(
        provider,
        provider_factory=get_provider,
        event_sink=failover_event,
        on_status=req.on_status,
        enabled=failover_enabled,
    )
    try:
        result = policy.complete(req)
    finally:
        if isinstance(req.on_delta, ReactionDeltaSink):
            req.on_delta.flush()
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = getattr(result, "usage", None)
    if usage is None and isinstance(getattr(result, "raw", None), dict):
        usage = normalize_usage(result.raw.get("usage"), model=req.model)
    if usage is not None:
        _record_llm_usage(
            session,
            usage,
            model=req.model,
            duration_ms=duration_ms,
            metadata=metadata,
        )
    if not req.tools:
        # Terminal rounds (round-cap synthesis, empty-reply nudge) offer no
        # tools: a coerced call could not execute, so coercion would silently
        # eat the only text the model produced. Raw markup in the reply is
        # visible noise; an empty reply is a dead end the user cannot react to.
        return result
    return _coerce_tool_calls(result)


def _main_impl(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Per-request loop: assemble trace, complete, or call a Cordis module"
    )
    parser.add_argument("--session", help="Thread id (ses_…); omit to resume the user's active session")
    parser.add_argument(
        "--detached-session",
        action="store_true",
        help="Use --session for this turn only. Do not store it as the person's active session. A session id starting with routine: is detached even without this flag.",
    )
    parser.add_argument("--channel", default="local", help="Alias scheme (telegram, http, cli, …)")
    parser.add_argument("--user", default="", help="Channel handle (chat id, login, …)")
    parser.add_argument("--user-id", default="", dest="user_id", help="Canonical person id (binds this alias)")
    parser.add_argument("--conversation", default="", help="Canonical room key platform:space:channel[:thread]")
    parser.add_argument("--chat-target", default="", dest="chat_target", help="Host-selected delivery target for this turn")
    parser.add_argument("--actor-json", default="", dest="actor_json", help="JSON object with sender kind/provider/subject/username/display_name/server_nick")
    parser.add_argument("--platform-message-id", default="", dest="platform_message_id", help="Inbound platform message id that triggered this turn")
    parser.add_argument("--room-mode", action="store_true", dest="room_mode", help="Multi-user room privacy/attribution mode (also AGENTS_ROOM_MODE=1)")
    parser.add_argument("--ambient", action="store_true", help="Ambient room turn: respond only if worth adding, else emit <agents-silence/>")
    parser.add_argument("--new-session", action="store_true", help="Start a new thread for this user")
    parser.add_argument("--project", default="", help="Current project for runtime_context")
    parser.add_argument(
        "--workspace",
        default="",
        help="Data workspace id (default: AGENTS_WORKSPACE). Modules, skills, "
        "schedules, memory rules and traces resolve inside this workspace.",
    )
    parser.add_argument("--message", default="", help="New user turn")
    parser.add_argument(
        "--attach",
        action="append",
        default=None,
        metavar="PATH",
        help="Attach a file (repeatable). Images are vision parts when AGENTS_VISION=1 or the provider advertises vision; otherwise the path is text.",
    )
    parser.add_argument("--limit", type=int, default=int(os.environ.get("AGENTS_HISTORY_LIMIT", "24")), help="History turns to rebuild")
    parser.add_argument("--system", default="", help="Optional instructions blob (stable prefix)")
    parser.add_argument("--provider", default="", help="Provider name (openai.default, echo, …)")
    parser.add_argument("--model", default="", help="Model id override (default: LLM_MODEL env or provider manifest model)")
    parser.add_argument(
        "--reasoning",
        default=(os.environ.get("HARNESS_REASONING", "auto").strip().lower() or "auto"),
        choices=("auto", "off", "low", "medium", "high"),
        help="Per-turn reasoning override (default: HARNESS_REASONING or auto). auto keeps the provider manifest; off/low/medium/high override it.",
    )
    parser.add_argument(
        "--turn-mode",
        default=(os.environ.get("HARNESS_TURN_MODE", "auto").strip().lower() or "auto"),
        choices=("auto", "fast", "agent", "deep"),
        help="Adaptive turn router override (default: HARNESS_TURN_MODE or auto). auto conservatively picks fast/agent/deep.",
    )
    parser.add_argument("--persona", default="", help="Persona id (<ws>/personas/<id> first, package fallback; default: AGENTS_PERSONA or the workspace default)")
    parser.add_argument(
        "--toolset",
        default="",
        help="Named toolset (AGENTS_TOOLSET). Restricts list_catalog/load_schema/call_job and the prompt module list to member globs from the config `toolsets` section. `all` clears.",
    )
    parser.add_argument("--assemble-only", action="store_true", help="Print reconstructed payload, no HTTP")
    parser.add_argument("--complete", action="store_true", help="Complete via the selected provider and record")
    parser.add_argument(
        "--deliver",
        default="",
        help="stream (TTY tokens) or buffered (one answer; thinking on stderr). Default from --channel.",
    )
    parser.add_argument("--list-modules", action="store_true", help="List MCP/skill/A2A/schedule modules")
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List OpenAI tools advertised from as_tool modules",
    )
    parser.add_argument("--list-providers", action="store_true", help="List completion providers")
    parser.add_argument("--call", metavar="NAME", help="Run one module or schedule by name (Cordis)")
    parser.add_argument("--check-term", metavar="FILE", help="Check a job-term JSON against the catalog")
    parser.add_argument("--reduce-term", metavar="FILE", help="Check, mix, and reduce a job-term JSON")
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=None,
        help="Explicit hard cap on tool-call rounds (AGENTS_MAX_TOOL_ROUNDS). Without it the adaptive governor extends productive rounds up to the emergency cap.",
    )
    parser.add_argument(
        "--unbounded",
        action="store_true",
        default=_env_truthy("AGENTS_UNBOUNDED"),
        help="Let productive tool rounds auto-extend up to the emergency cap (default: AGENTS_UNBOUNDED).",
    )
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Cryptographically seal session tool calls and emit seal digest in trailer",
    )
    args = parser.parse_args(argv)
    args.reasoning = str(getattr(args, "reasoning", "auto") or "auto").strip().lower()
    if args.reasoning not in ("auto", "off", "low", "medium", "high"):
        parser.error("--reasoning must be one of: auto, off, low, medium, high")
    args.turn_mode = str(getattr(args, "turn_mode", "auto") or "auto").strip().lower()
    if args.turn_mode not in ("auto", "fast", "agent", "deep"):
        parser.error("--turn-mode must be one of: auto, fast, agent, deep")
    try:
        args.actor = _parse_actor_json(args.actor_json)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"Error: invalid --actor-json: {exc}", file=sys.stderr)
        return 2
    if args.chat_target:
        os.environ["AGENTS_CHAT_TARGET"] = args.chat_target
    if args.conversation:
        os.environ["AGENTS_CONVERSATION"] = args.conversation

    if args.complete:
        emit_sideband("status", stage="context", text="loading context...")

    ws = None
    if args.workspace:
        # CLI entry selection: validate the id, then pin the process env so
        # every downstream resolver call sees the same workspace.
        from agents_workspace import Host

        host = Host.from_env()
        if not host.workspace_exists(args.workspace):
            print(f"Error: unknown workspace: {args.workspace}", file=sys.stderr)
            return 2
        ws = host.workspace(args.workspace)
        os.environ["AGENTS_WORKSPACE"] = ws.id
    from .personas import apply_memory_env, resolve_persona_id
    persona_id = resolve_persona_id(args.persona, workspace=ws)
    os.environ["AGENTS_PERSONA"] = persona_id
    apply_memory_env(persona_id, os.environ, workspace=ws)
    if args.toolset:
        os.environ["AGENTS_TOOLSET"] = args.toolset.strip()

    try:
        from . import __version__
        from .updates import check_for_updates
        check_for_updates("agents-harness", __version__)
    except Exception:
        pass

    if args.check_term:
        from .kernel import main as kernel_main

        return kernel_main([args.check_term, "--check"])
    if args.reduce_term:
        from .kernel import main as kernel_main

        return kernel_main([args.reduce_term, "--reduce"])

    if args.list_tools:
        print("tools:")
        for t in openai_tools(workspace=ws):
            fn = t["function"]
            print(f"  {fn['name']:<24} {fn.get('description', '')}")
        return 0

    if args.list_modules:
        print("modules:")
        for m in list_modules(workspace=ws):
            tool = openai_tool_name(m) if m.get("as_tool") else ""
            extra = f" tool={tool}" if tool else ""
            print(
                f"  {m['name']:<20} kind={m['kind']:<8} when={m['when']:<12} {m['verb']}{extra}"
            )
        print("schedules:")
        for s in list_schedules():
            print(f"  {s['name']:<20} cadence={s['cadence']:<8} {s['verb']}")
        print("providers:")
        for p in list_providers():
            print(f"  {p['name']:<20} kind={p['kind']:<14} {p['verb']}")
        print("tools:")
        for t in openai_tools(workspace=ws):
            print(f"  {t['function']['name']}")
        return 0

    if args.list_providers:
        print("providers:")
        for p in list_providers():
            print(f"  {p['name']:<20} kind={p['kind']:<14} {p['verb']}")
        return 0

    if args.call:
        mod = find_module(args.call, workspace=ws)
        if mod is None:
            match = [s for s in list_schedules() if s["name"].lower() == args.call.lower()]
            if not match:
                print(f"Error: no module or schedule named '{args.call}'", file=sys.stderr)
                return 1
            res = execute_job(match[0])
        else:
            res = execute_job(mod)
        return 0 if res.get("status") == "SUCCESS" else 1

    if not args.session and not args.user and not args.user_id:
        print("Error: --session, --user, or --user-id is required", file=sys.stderr)
        return 1

    from .user_profile import load_user_profile

    resolved = _resolve_identity(args)
    session = resolved.session.id
    # Child turns (delegate/persona) keep the root ref they inherited;
    # this is the session spawned tools attribute host binding to.
    os.environ.setdefault("AGENTS_PARENT_SESSION", session)
    user_text = args.message or ""
    room_mode = _room_mode(args)
    ws_shared = bool(
        ws is not None
        and callable(getattr(ws, "is_shared", None))
        and ws.is_shared()
    )
    profile = load_user_profile(ws)
    project = (args.project or "").strip()
    # agents-traces 0.1.2 dropped ``UserRecord.timezone``; the profile is the
    # remaining source. ``getattr`` keeps older agents-traces installs working.
    identity_tz = getattr(resolved.user, "timezone", "") or ""
    timezone_name = (identity_tz or profile.get("timezone") or "").strip()
    actor = _turn_actor(args, resolved, role="user")
    speaker_label = _speaker_label(actor) if room_mode else ""
    if room_mode or ws_shared:
        # A shared room/workspace must not import one member's host-local
        # private profile. Speaker attribution travels on chat events;
        # runtime identity/aliases stay out.
        profile = {"display": "", "work": "", "timezone": "", "did": ""}
        timezone_name = ""
    speaker_profile: dict[str, str] = {}
    if ws_shared or room_mode:
        from .user_profile import load_speaker_profile

        speaker_profile = load_speaker_profile(
            ws, resolved.user.id or getattr(args, "user_id", "") or getattr(args, "user", "") or ""
        )

    # Chat commands on session traces. They are ops, not user turns — the
    # command text is not recorded as a message.
    retry_turn = False
    slash, _, slash_arg = user_text.strip().partition(" ")
    slash = slash.lower()
    if slash in ("/undo", "/compress", "/retry"):
        from .session_ops import compress_session, rewind_after_last_user, undo_last_turn

        mode, on_status, on_delta, on_thought, emit = bind_delivery(args.channel, override=args.deliver)
        if slash == "/undo":
            res = undo_last_turn(session)
            text = (
                f"Undone last turn ({res['undone_events']} events)."
                if res.get("ok")
                else f"Nothing to undo: {res.get('error')}."
            )
            emit(text)
            _emit_trailer(emit, session=session, user_id=resolved.user.id, alias=resolved.alias, mode=mode)
            return 0 if res.get("ok") else 1
        if slash == "/compress":
            try:
                keep = int(slash_arg) if slash_arg.strip() else 6
            except ValueError:
                keep = 6
            res = compress_session(session, keep_last=max(1, keep))
            text = (
                f"Compressed {res['covered_events']} earlier events into a context frame."
                if res.get("ok")
                else f"Nothing to compress: {res.get('error')}."
            )
            emit(text)
            _emit_trailer(emit, session=session, user_id=resolved.user.id, alias=resolved.alias, mode=mode)
            return 0 if res.get("ok") else 1
        res = rewind_after_last_user(session)
        if not res.get("ok"):
            emit(f"Nothing to retry: {res.get('error')}.")
            _emit_trailer(emit, session=session, user_id=resolved.user.id, alias=resolved.alias, mode=mode)
            return 1
        retry_turn = True
        user_text = ""

    turn_started_at = time.perf_counter()
    turn_started_epoch = time.time()
    _TURN_TOKEN_SPEND[0] = 0
    attachments = [str(item) for item in (args.attach or []) if str(item).strip()]
    session_events: list[Any] | None = None
    pure_conversational = not attachments and is_pure_conversational(user_text)
    turn_tier = classify_turn(
        user_text,
        mode=args.turn_mode,
        has_attachments=bool(attachments),
        history_has_tools=False,
    )
    if args.turn_mode == "auto" and turn_tier == "fast" and not pure_conversational:
        session_events = _session_events(session)
        history_has_tools = _history_has_tools(
            session,
            limit=args.limit,
            events=session_events,
        )
        if history_has_tools:
            turn_tier = classify_turn(
                user_text,
                mode=args.turn_mode,
                has_attachments=bool(attachments),
                history_has_tools=True,
            )
    emit_sideband("tier", tier=turn_tier, mode=args.turn_mode)
    provider_name = args.provider
    if not provider_name:
        try:
            from .model import selected_provider_name

            provider_name = os.environ.get("LLM_PROVIDER", "").strip() or selected_provider_name()
        except Exception:
            provider_name = os.environ.get("LLM_PROVIDER", "").strip()
    # Turns this one starts (specialists, delegates) run on the same model
    # unless told otherwise; tool processes cannot see the argv pick.
    for key, value in (
        ("AGENTS_TURN_PROVIDER", provider_name),
        ("AGENTS_TURN_MODEL", args.model),
        ("AGENTS_TURN_REASONING", args.reasoning),
    ):
        if value:
            os.environ[key] = str(value)
        else:
            os.environ.pop(key, None)

    prior_llm_provider = os.environ.get("LLM_PROVIDER")
    prior_llm_model = os.environ.get("LLM_MODEL")
    if provider_name:
        os.environ["LLM_PROVIDER"] = provider_name
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    try:
        return _completion_turn(
            args=args,
            ws=ws,
            resolved=resolved,
            session=session,
            user_text=user_text,
            retry_turn=retry_turn,
            attachments=attachments,
            turn_tier=turn_tier,
            session_events=session_events,
            profile=profile,
            project=project,
            timezone_name=timezone_name,
            actor=actor,
            room_mode=room_mode,
            ws_shared=ws_shared,
            speaker_label=speaker_label,
            speaker_profile=speaker_profile,
            persona_id=persona_id,
            provider_name=provider_name,
            turn_started_at=turn_started_at,
            turn_started_epoch=turn_started_epoch,
        )
    finally:
        if prior_llm_provider is None:
            os.environ.pop("LLM_PROVIDER", None)
        else:
            os.environ["LLM_PROVIDER"] = prior_llm_provider
        if prior_llm_model is None:
            os.environ.pop("LLM_MODEL", None)
        else:
            os.environ["LLM_MODEL"] = prior_llm_model


def _completion_turn(
    *,
    args: argparse.Namespace,
    ws: Any,
    resolved: Any,
    session: str,
    user_text: str,
    retry_turn: bool,
    attachments: list[str],
    turn_tier: str,
    session_events: list[Any] | None,
    profile: dict[str, Any],
    project: str,
    timezone_name: str,
    actor: dict[str, Any],
    room_mode: bool,
    ws_shared: bool,
    speaker_label: str,
    speaker_profile: dict[str, str],
    persona_id: str,
    provider_name: str,
    turn_started_at: float,
    turn_started_epoch: float,
) -> int:
    provider_manifest = find_provider(provider_name) if provider_name else None
    vision = vision_enabled(provider_manifest)

    system = args.system
    if system:
        from pathlib import Path
        try:
            p = Path(system)
            if p.is_file():
                system = p.read_text(encoding="utf-8")
        except Exception:
            pass

    if persona_id:
        from .personas import persona_system_append

        system = persona_system_append(persona_id, base=system, workspace=ws)

    _clock_on = os.environ.get("AGENTS_CLOCK", "1").strip().lower() not in (
        "0", "false", "no", "off")
    messages = build_payload(
        session,
        user_text,
        limit=args.limit,
        system=system,
        include_clock=_clock_on,
        user_id="" if room_mode else resolved.user.id,
        user_display=profile.get("display", ""),
        work=profile.get("work", ""),
        project=project,
        timezone_name=timezone_name,
        aliases=[] if room_mode else resolved.user.aliases,
        # AGENTS_CLOCK=0 suppresses every real-time leak for frozen/replay
        # worlds: the <clock> message AND the session start_date stamp.
        start_date=resolved.session.start_date if _clock_on else "",
        attachments=attachments,
        vision=vision,
        workspace=ws,
        channel=args.channel,
        turn_tier=turn_tier,
        session_events=session_events,
        room_mode=room_mode,
        speaker_label=speaker_label,
        ws_shared=ws_shared,
        speaker_profile=speaker_profile,
        persona_id=persona_id,
        allow_reactions=bool(args.conversation or args.chat_target),
        ambient=bool(getattr(args, "ambient", False)),
    )
    if args.assemble_only or not args.complete:
        print(
            json.dumps(
                {
                    "session": session,
                    "user_id": resolved.user.id,
                    "alias": resolved.alias,
                    "start_date": resolved.session.start_date,
                    "turn_tier": turn_tier,
                    "messages": messages,
                    "tools": openai_tools(workspace=ws),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        if not args.complete:
            return 0

    if not user_text and not attachments and not args.assemble_only and not retry_turn:
        print("Error: --message is required unless --assemble-only with existing history", file=sys.stderr)
        return 1

    provider = get_provider(args.provider or provider_name)
    mode, on_status, on_delta, on_thought, emit = bind_delivery(args.channel, override=args.deliver)
    if user_text or attachments:
        recorded = user_text
        if attachments:
            suffix = "\n".join(f"[attach] {path}" for path in attachments)
            recorded = f"{recorded}\n{suffix}".strip() if recorded else suffix
        _record(
            session,
            "user",
            recorded,
            args.channel,
            args.user,
            resolved.user.id,
            project=project,
            actor=actor,
            conversation=args.conversation,
            platform_message_id=args.platform_message_id,
            delivery_kind="initial",
            room_mode=room_mode,
        )
    tools = openai_tools(workspace=ws)
    model_override = args.model
    if not model_override:
        try:
            from .model import selected_model

            model_override = selected_model()
        except Exception:
            model_override = ""
    completion_extra = _reasoning_extra(args.reasoning)
    if turn_tier == "fast" and args.reasoning == "auto":
        completion_extra = _reasoning_extra("off")
    compaction_enabled = os.environ.get("AGENTS_COMPACTION", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }
    turn_run = os.environ.get("AGENTS_RUN_ID", "").strip() or f"run_{uuid.uuid4().hex[:16]}"
    os.environ["AGENTS_RUN_ID"] = turn_run
    os.environ["AGENTS_SESSION_ID"] = session
    os.environ["AGENTS_RESOLVED_USER_ID"] = str(resolved.user.id or "")
    turn_trace_metadata = {"turn_tier": turn_tier}
    last_scratch = ""
    streamed_round_parts: list[str] = []
    turn_thoughts: list[str] = []
    thought_emitted_current = False
    pending_thought_separator = False
    route_tool_sequence: list[str] = []
    route_first_action_at: list[float | None] = [None]
    turn_cache: dict[tuple[str, str], tuple[str, str]] = {}
    turn_receipts: list[dict[str, Any]] = []
    turn_clarifies: list[dict[str, Any]] = []
    turn_events: list[dict[str, Any]] = []
    turn_artifacts: list[dict[str, Any]] = []
    turn_succeeded_tools: list[str] = []

    def _joined_thinking() -> str:
        text = "".join(turn_thoughts).strip()
        if len(text) > 32_000:
            return text[:32_000] + "\n… [truncated]"
        return text

    def capture_thought(piece: str) -> None:
        nonlocal thought_emitted_current, pending_thought_separator
        if piece:
            if pending_thought_separator and turn_thoughts:
                turn_thoughts.append("\n\n")
                pending_thought_separator = False
            turn_thoughts.append(str(piece))
            thought_emitted_current = True
        if on_thought:
            on_thought(piece)

    def capture_delta(piece: str) -> None:
        nonlocal last_scratch
        if piece:
            streamed_round_parts.append(str(piece))
            partial = "".join(streamed_round_parts).strip()
            if partial:
                last_scratch = partial
        if on_delta:
            on_delta(piece)

    def persist_partial_assistant(*, interrupted: bool = False, error: str = "") -> None:
        thinking = _joined_thinking()
        if not (last_scratch or thinking):
            return
        _record(
            session,
            "assistant",
            last_scratch,
            args.channel,
            args.user,
            resolved.user.id,
            project=project,
            actor=_turn_actor(args, resolved, role="assistant"),
            conversation=args.conversation,
            room_mode=room_mode,
            artifacts=turn_artifacts,
            thinking=thinking,
            interrupted="stopped" if interrupted else "failed",
            error=error,
        )

    def turn_request(
        request_messages: list[dict[str, Any]],
        request_tools: list[dict[str, Any]] | None,
    ) -> CompletionRequest:
        nonlocal thought_emitted_current, pending_thought_separator
        if thought_emitted_current and turn_thoughts:
            pending_thought_separator = True
        thought_emitted_current = False
        streamed_round_parts.clear()
        return CompletionRequest(
            model=model_override,
            messages=request_messages,
            tools=request_tools,
            extra=dict(completion_extra),
            on_status=on_status,
            on_delta=capture_delta,
            on_thought=capture_thought,
        )

    req = turn_request(messages, tools or None)
    governor = LoopGovernor(
        mode=turn_tier,
        explicit_max_rounds=_explicit_max_tool_rounds(args),
        unbounded=bool(getattr(args, "unbounded", False)),
    )
    steer_offset = 0

    def drain_steering() -> int:
        nonlocal steer_offset
        additions, steer_offset = _drain_steering(
            session,
            args,
            resolved,
            project=project,
            room_mode=room_mode,
            offset=steer_offset,
        )
        if additions:
            messages.extend(additions)
        return len(additions)

    def compact_followup_messages() -> dict[str, Any] | None:
        nonlocal messages
        if not compaction_enabled:
            return None
        compacted, stats = compact_mid_turn(
            messages,
            context_window=resolve_context_window(model_override or ""),
        )
        if stats is None:
            return None
        messages = compacted
        emit_sideband("compaction", **stats)
        summary = ""
        if stats.get("tier") == 2:
            summary = next(
                (
                    str(msg.get("content") or "")
                    for msg in compacted
                    if str(msg.get("content") or "").startswith("[Compacted Working State]")
                ),
                "",
            )
        if not summary:
            summary = (
                "Mid-turn context compaction: "
                f"{stats.get('messages_compacted', 0)} bulky tool outputs compressed "
                f"({stats.get('before_tokens', 0)} -> {stats.get('after_tokens', 0)} estimated tokens)."
            )
        _record_compaction(session, build_compaction_frame(session, stats, summary))
        return stats

    if _interrupted():
        print("[!] interrupted", file=sys.stderr)
        persist_partial_assistant(interrupted=True)
        _emit_trailer(
            emit,
            session=session,
            user_id=resolved.user.id,
            alias=resolved.alias,
            mode=mode,
            interrupted=True,
        )
        return 0
    try:
        result = _complete_once(provider, req, session=session, metadata=turn_trace_metadata)
    except Exception as e:
        err_msg = str(e).strip() or e.__class__.__name__
        print(f"Turn error: {err_msg}", file=sys.stderr)
        persist_partial_assistant(error=err_msg)
        emit(_failure_text(e, err_msg))
        _emit_trailer(
            emit,
            session=session,
            user_id=resolved.user.id,
            alias=resolved.alias,
            mode=mode,
        )
        return 1

    if (result.text or "").strip():
        last_scratch = result.text.strip()

    repair_noticed: set[tuple[Any, Any]] = set()
    repair_attempts = 0
    post_steer_continuations = 0
    try:
        repair_max = int(os.environ.get("AGENTS_REPAIR_MAX", "2"))
    except ValueError:
        repair_max = 2
    repair_enabled = os.environ.get("AGENTS_REPAIR_FAILED_MUTATIONS", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }
    governor_stop = False

    while True:
        if _interrupted():
            print("[!] interrupted", file=sys.stderr)
            persist_partial_assistant(interrupted=True)
            _emit_trailer(
                emit,
                session=session,
                user_id=resolved.user.id,
                alias=resolved.alias,
                mode=mode,
                interrupted=True,
            )
            return 0
        if not result.tool_calls:
            if post_steer_continuations < _POST_RESPONSE_STEER_CAP:
                steering_at = len(messages)
                if drain_steering():
                    post_steer_continuations += 1
                    messages.insert(
                        steering_at,
                        {"role": "assistant", "content": result.text or None},
                    )
                    compact_followup_messages()
                    try:
                        result = _complete_once(
                            provider,
                            turn_request(messages, tools),
                            session=session,
                            metadata=turn_trace_metadata,
                        )
                    except Exception:
                        break
                    if (result.text or "").strip():
                        last_scratch = result.text.strip()
                    continue
            # Truthfulness invariant: a turn may not end while a mutating
            # call this turn failed and was neither repaired nor disclosed.
            # Each distinct failure is named exactly once — a genuinely
            # impossible op must not be nagged about repeatedly, but the
            # model always gets one explicit chance to correct or disclose.
            if repair_enabled and turn_events:
                unrepaired = [
                    ev
                    for ev in _unrepaired_mutation_failures(turn_events)
                    if (ev.get("tool"), ev.get("error")) not in repair_noticed
                ]
                if unrepaired and repair_attempts < repair_max:
                    repair_attempts += 1
                    for ev in unrepaired:
                        repair_noticed.add((ev.get("tool"), ev.get("error")))
                    prior_answer = (result.text or "").strip()
                    messages.append({"role": "assistant", "content": result.text or None})
                    messages.append(
                        {
                            "role": "user",
                            "content": _repair_notice(unrepaired, succeeded_tools=turn_succeeded_tools),
                        }
                    )
                    drain_steering()
                    compact_followup_messages()
                    prior_scratch = last_scratch
                    try:
                        result = _complete_once(
                            provider,
                            turn_request(messages, tools),
                            session=session,
                            metadata=turn_trace_metadata,
                        )
                    except Exception:
                        last_scratch = prior_scratch
                        break
                    if not result.tool_calls and (result.text or "").strip():
                        merged = _merge_followup_reply(prior_answer, result.text.strip())
                        result.text = merged
                        last_scratch = merged
                    elif (result.text or "").strip():
                        last_scratch = result.text.strip()
                    continue
            break
        prev_receipts = len(turn_receipts)
        tool_msgs = _run_tool_calls(
            result.tool_calls,
            session=session,
            default_user=args.user,
            default_channel=args.channel,
            default_timezone=timezone_name,
            on_status=on_status,
            turn_cache=turn_cache,
            receipts=turn_receipts,
            clarifies=turn_clarifies,
            workspace=ws,
            events=turn_events,
            room_mode=room_mode,
            artifacts=turn_artifacts,
            run=turn_run,
            tool_sequence=route_tool_sequence,
            first_action_at=route_first_action_at,
            succeeded_tools=turn_succeeded_tools,
        )
        decision = governor.record_round(
            result.tool_calls,
            tool_msgs,
            new_receipts=len(turn_receipts) - prev_receipts,
        )
        if decision.checkpoint:
            emit_sideband("checkpoint", **decision.checkpoint)
        messages.append(
            {
                "role": "assistant",
                "content": result.text or None,
                "tool_calls": result.tool_calls,
            }
        )
        messages.extend(tool_msgs)
        drain_steering()
        if _interrupted():
            print("[!] interrupted", file=sys.stderr)
            persist_partial_assistant(interrupted=True)
            _emit_trailer(
                emit,
                session=session,
                user_id=resolved.user.id,
                alias=resolved.alias,
                mode=mode,
                interrupted=True,
            )
            return 0
        if turn_clarifies:
            break
        governor_stop = decision.action in ("stop_stall", "stop_cap")
        round_tools = None if governor_stop else tools
        if decision.action == "nudge":
            notice = decision.nudge_message or "Change strategy or wrap up."
            if decision.budget_hint:
                notice += "\n" + decision.budget_hint
            messages.append({"role": "user", "content": f"[System Notice: {notice}]"})
        elif governor_stop:
            if decision.action == "stop_stall":
                reason = decision.stop_reason or "tool rounds stopped making progress"
            else:
                reason = decision.stop_reason or "tool round cap reached"
            prefix = "Tool execution stalled" if decision.action == "stop_stall" else "Tool execution round limit reached"
            notice = (
                f"[System Notice: {prefix}: {reason}. Tools are now disabled. "
                "Please synthesize your final response now: summarize what was completed, "
                "note any tool issues, and answer the user.]"
            )
            if decision.budget_hint:
                notice += "\n" + decision.budget_hint
            messages.append({"role": "user", "content": notice})
        compact_followup_messages()
        try:
            result = _complete_once(
                provider,
                turn_request(messages, round_tools),
                session=session,
                metadata=turn_trace_metadata,
            )
        except Exception as e:
            err_msg = str(e).strip() or e.__class__.__name__
            print(f"Turn error: {err_msg}", file=sys.stderr)
            persist_partial_assistant(error=err_msg)
            emit(_failure_text(e, err_msg, last_scratch))
            _emit_trailer(
                emit,
                session=session,
                user_id=resolved.user.id,
                alias=resolved.alias,
                mode=mode,
            )
            return 1

        if (result.text or "").strip():
            last_scratch = result.text.strip()
        if governor_stop:
            break

    if result.tool_calls and not (result.text or "").strip() and not governor_stop:
        tool_msgs = _run_tool_calls(
            result.tool_calls,
            session=session,
            default_user=args.user,
            default_channel=args.channel,
            default_timezone=timezone_name,
            on_status=on_status,
            turn_cache=turn_cache,
            receipts=turn_receipts,
            workspace=ws,
            room_mode=room_mode,
            artifacts=turn_artifacts,
            run=turn_run,
            tool_sequence=route_tool_sequence,
            first_action_at=route_first_action_at,
            succeeded_tools=turn_succeeded_tools,
        )
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": result.tool_calls,
            }
        )
        messages.extend(tool_msgs)
        drain_steering()
        messages.append(
            {
                "role": "user",
                "content": "[System Notice: Provide your final summary to the user now.]",
            }
        )
        try:
            result = _complete_once(
                provider,
                turn_request(messages, None),
                session=session,
                metadata=turn_trace_metadata,
            )
        except Exception as e:
            err_msg = str(e).strip() or e.__class__.__name__
            print(f"Turn error: {err_msg}", file=sys.stderr)
            persist_partial_assistant(error=err_msg)
            emit(_failure_text(e, err_msg, last_scratch))
            _emit_trailer(
                emit,
                session=session,
                user_id=resolved.user.id,
                alias=resolved.alias,
                mode=mode,
            )
            return 1

        if (result.text or "").strip():
            last_scratch = result.text.strip()

    final_text = (result.text or "").strip() or last_scratch
    if not final_text and not turn_clarifies:
        # Reasoning models can end a turn on reasoning alone — empty content,
        # no tool calls. Ask once for the visible reply before giving up.
        messages.append(
            {
                "role": "user",
                "content": "[System Notice: Respond to the user now with your answer.]",
            }
        )
        try:
            result = _complete_once(
                provider,
                turn_request(messages, None),
                session=session,
                metadata=turn_trace_metadata,
            )
        except Exception:
            result = None
        if result is not None and (result.text or "").strip():
            final_text = result.text.strip()
    response_flags: list[str] = []
    if turn_clarifies:
        # The turn ends with the question; channels render options where they can.
        ask = turn_clarifies[-1]
        lines = [ask["question"]]
        for i, opt in enumerate(ask.get("options") or [], 1):
            lines.append(f"{i}. {opt}")
        final_text = "\n".join(lines)
        response_flags = []
    if final_text and not turn_clarifies:
        findings = final_check_findings(final_text, turn_receipts)
        if findings:
            messages.append({"role": "assistant", "content": final_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "[Harness check] "
                        + " ".join(findings)
                        + " Revise the reply. Do not claim a side effect that has no successful receipt in this turn. "
                        + "IMPORTANT: Return the COMPLETE standalone revised reply (the user will not see your previous draft)."
                    ),
                }
            )
            try:
                revised = _complete_once(
                    provider,
                    turn_request(messages, None),
                    session=session,
                    metadata=turn_trace_metadata,
                )
            except Exception as exc:
                err_msg = str(exc).strip() or exc.__class__.__name__
                print(f"Final check revision failed: {err_msg}", file=sys.stderr)
                revised = None
            if revised is not None and (revised.text or "").strip():
                revised_text = revised.text.strip()
                merged_revision = _merge_followup_reply(final_text, revised_text)
                if merged_revision != revised_text and not final_check_findings(revised_text, turn_receipts):
                    final_text = merged_revision
                else:
                    final_text = revised_text
            response_flags = final_check_findings(final_text, turn_receipts)
            if response_flags:
                print(
                    "response flagged: " + "; ".join(response_flags),
                    file=sys.stderr,
                )
    final_text, reaction_directives = _extract_reaction_directives(final_text)
    if final_text:
        _record(
            session,
            "assistant",
            final_text,
            args.channel,
            args.user,
            resolved.user.id,
            project=project,
            actor=_turn_actor(args, resolved, role="assistant"),
            conversation=args.conversation,
            room_mode=room_mode,
            artifacts=turn_artifacts,
            question=turn_clarifies[-1] if turn_clarifies else None,
            thinking=_joined_thinking(),
        )

    seal_digest, seal_error = "", ""
    if getattr(args, "seal", False):
        seal_digest, seal_error = _seal_session(session)
        if on_status:
            if seal_digest:
                on_status(f"trace sealed ({seal_digest[:16]}...)")
            else:
                on_status(f"trace not sealed: {seal_error}")

    catalog_rows = 0
    if turn_tier != "fast":
        try:
            catalog_rows = len(list_modules(workspace=ws))
        except Exception:
            catalog_rows = 0
    first_action_ms = None
    if route_first_action_at[0] is not None:
        first_action_ms = round((route_first_action_at[0] - turn_started_at) * 1000.0, 1)
    route_metadata = {
        "tier": turn_tier,
        "attachments": len(attachments),
        "catalog_rows": catalog_rows,
        "tool_sequence": route_tool_sequence[:32],
        "time_to_first_action": first_action_ms,
    }
    emit_sideband("route.decided", **route_metadata)
    _record_route_decision(session, route_metadata)
    try:
        from .mission_budget import record_turn_spend

        spend_result = record_turn_spend(
            tokens=_TURN_TOKEN_SPEND[0], started_at=turn_started_epoch, workspace=ws
        )
        if spend_result.get("exceeded") not in ("", None):
            emit_sideband(
                "mission.budget",
                mission=os.environ.get("AGENTS_MISSION_ID", ""),
                exceeded=str(spend_result.get("exceeded") or ""),
                item=str((spend_result.get("item") or {}).get("id") or ""),
            )
    except Exception:
        pass
    if turn_artifacts:
        emit_sideband("artifacts", artifacts=turn_artifacts)
    emit(final_text)
    _emit_trailer(
        emit,
        session=session,
        user_id=resolved.user.id,
        alias=resolved.alias,
        mode=mode,
        seal_digest=seal_digest,
        seal_error=seal_error,
        response_flags=response_flags,
        clarify=turn_clarifies[-1] if turn_clarifies else None,
        reactions=reaction_directives,
        conversation=args.conversation,
        chat_target=args.chat_target,
        artifacts=turn_artifacts,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the loop, restoring host-level env vars it sets for children."""
    saved = {
        k: os.environ.get(k)
        for k in (
            "AGENTS_PERSONA",
            "AGENTS_WORKSPACE",
            "AGENTS_TOOLSET",
            "AGENTS_CHAT_TARGET",
            "AGENTS_CONVERSATION",
            "AGENTS_RUN_ID",
            "AGENTS_SESSION_ID",
        )
    }
    try:
        return _main_impl(argv)
    finally:
        for key, val in saved.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


if __name__ == "__main__":
    sys.exit(main())
