"""Mid-turn hierarchical context compaction.

Pure deterministic helpers for ``runner.loop``. Compaction is a projection of
the in-memory conversation only: bulky observations are replaced by short
heads plus content references, while the append-only trace keeps the raw turn.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

_REF_RE = re.compile(r"<(?:ref|page)\b[^>]*>", re.IGNORECASE)
_ERROR_LINE_RE = re.compile(
    r"\b(error|failed|failure|exception|denied|refused|timeout|traceback|"
    r"decided|decision|because|instead|blocked)\b",
    re.IGNORECASE,
)
_RECEIPT_LINE_RE = re.compile(
    r"\b(receipt|verified|created|updated|edited|wrote|written|fixed|passed|"
    r"success|committed|recorded)\b",
    re.IGNORECASE,
)
_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"'`<>|]+|(?:^|(?<=\s))(?:\.{1,2}[\\/]|/)[^\s\"'`<>|]+|"
    r"(?<!\w)(?:[\w.-]+[\\/])+[\w.-]+)"
)


def _json_text(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _plain_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
                elif item.get("type") == "image_url":
                    parts.append("[image]")
        if parts:
            return "\n".join(parts)
    return _json_text(content)


def estimate_tokens(messages: list[dict]) -> int:
    """Fast deterministic chars/4 estimate over text and tool-call payloads."""
    total = 0
    for msg in messages or []:
        if not isinstance(msg, dict):
            total += len(str(msg))
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text_len = len(content)
        else:
            text_len = len(_json_text(content)) if content is not None else 0
        tool_calls = msg.get("tool_calls")
        tool_len = len(_json_text(tool_calls)) if tool_calls else 0
        total += (
            len(str(msg.get("role") or ""))
            + len(str(msg.get("name") or ""))
            + len(str(msg.get("tool_call_id") or ""))
            + text_len
            + tool_len
        )
    return total // 4


def resolve_context_window(model: str = "") -> int:
    """Resolve the active context window, with env override winning."""
    raw = os.environ.get("AGENTS_CONTEXT_WINDOW", "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    token = (model or "").strip().lower()
    if "claude" in token or "gemini" in token:
        return 200_000
    if "gpt-4o" in token or "deepseek" in token:
        return 128_000
    return 128_000


def _leading_system_end(messages: list[dict]) -> int:
    end = 0
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "system":
            break
        end += 1
    return end


def _tool_round_indices(messages: list[dict]) -> list[int]:
    return [
        index
        for index, msg in enumerate(messages)
        if isinstance(msg, dict) and msg.get("role") == "assistant" and bool(msg.get("tool_calls"))
    ]


def _tail_start(messages: list[dict], keep_recent_rounds: int) -> int:
    rounds = _tool_round_indices(messages)
    if not rounds:
        return len(messages)
    index = max(0, len(rounds) - max(1, keep_recent_rounds))
    return rounds[index]


def _goal_index(messages: list[dict]) -> int:
    rounds = _tool_round_indices(messages)
    stop = rounds[0] if rounds else len(messages)
    fallback = -1
    for index in range(stop - 1, -1, -1):
        msg = messages[index]
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        text = _plain_text(msg.get("content")).strip()
        if not text:
            continue
        if fallback < 0:
            fallback = index
        if not text.startswith("[System Notice:"):
            return index
    return fallback


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _refs(text: str) -> list[str]:
    return _unique([match.group(0) for match in _REF_RE.finditer(text or "")])


def _clip(text: str, limit: int = 220) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 1)].rstrip() + "…"


def _compact_tool_body(text: str, refs: list[str]) -> str:
    head = text[:360].strip()
    lines = []
    if head:
        lines.append(head)
    lines.extend(refs)
    lines.append(f"[compacted_tool_output: {len(text)} chars]")
    return "\n".join(lines)


def _matching_lines(text: str, pattern: re.Pattern[str], *, cap: int) -> list[str]:
    out: list[str] = []
    for line in (text or "").splitlines():
        clean = _clip(line)
        if len(clean) < 8 or not pattern.search(clean):
            continue
        if clean not in out:
            out.append(clean)
        if len(out) >= cap:
            break
    return out


def _paths(text: str, *, cap: int = 12) -> list[str]:
    out: list[str] = []
    for match in _PATH_RE.finditer(text or ""):
        token = match.group(0).strip().rstrip(".,;:)]}")
        if len(token) < 5 or token in out:
            continue
        out.append(token)
        if len(out) >= cap:
            break
    return out


def _state_goal(text: str) -> str:
    if not (text or "").startswith("[Compacted Working State]"):
        return ""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != "Goal:":
            continue
        for item in lines[index + 1 :]:
            clean = item.strip()
            if clean.startswith("- "):
                return clean[2:].strip()
            if clean:
                break
    return ""


def _state_sections(text: str) -> dict[str, list[str]]:
    if not (text or "").startswith("[Compacted Working State]"):
        return {}
    names = {"Goal", "Verified Receipts/Paths", "Errors/Decisions", "Refs", "Working Notes"}
    sections: dict[str, list[str]] = {}
    current = ""
    for line in text.splitlines():
        clean = line.strip()
        if clean.endswith(":") and clean[:-1] in names:
            current = clean[:-1]
            sections.setdefault(current, [])
            continue
        if clean.startswith("Messages compacted:"):
            current = ""
            continue
        if current and clean.startswith("- "):
            value = clean[2:].strip()
            if value != "none captured":
                sections.setdefault(current, []).append(value)
    return sections


def _working_state_summary(middle: list[dict], goal_text: str) -> tuple[str, list[str]]:
    refs: list[str] = []
    receipt_lines: list[str] = []
    error_lines: list[str] = []
    path_tokens: list[str] = []
    notes: list[str] = []
    goal_note = _clip(goal_text, 180)
    for msg in middle:
        if not isinstance(msg, dict):
            continue
        text = _plain_text(msg.get("content"))
        prior_state = _state_sections(text)
        if prior_state:
            refs.extend(prior_state.get("Refs", []))
            receipt_lines.extend(
                line for line in prior_state.get("Verified Receipts/Paths", []) if line not in receipt_lines
            )
            error_lines.extend(
                line for line in prior_state.get("Errors/Decisions", []) if line not in error_lines
            )
            for note in prior_state.get("Working Notes", []):
                if note not in notes and len(notes) < 10:
                    notes.append(note)
            continue
        refs.extend(_refs(text))
        receipt_lines.extend(
            line for line in _matching_lines(text, _RECEIPT_LINE_RE, cap=10) if line not in receipt_lines
        )
        error_lines.extend(
            line for line in _matching_lines(text, _ERROR_LINE_RE, cap=10) if line not in error_lines
        )
        path_tokens.extend(path for path in _paths(text) if path not in path_tokens)
        role = str(msg.get("role") or "message")
        if role in ("user", "assistant") and text.strip() and len(notes) < 10:
            note = _clip(text, 180)
            if note and not note.startswith("[System Notice:") and note != goal_note:
                notes.append(f"{role}: {note}")
        elif role == "system" and text.strip() and len(notes) < 10:
            note = _clip(text, 180)
            if note:
                notes.append(f"system: {note}")

    refs = _unique(refs)
    receipt_lines = receipt_lines[:10]
    error_lines = error_lines[:10]
    path_tokens = path_tokens[:12]
    notes = notes[:10]
    receipt_entries = _unique(receipt_lines + [f"path: {path}" for path in path_tokens])

    def section(lines: list[str]) -> list[str]:
        return [f"- {line}" for line in lines] if lines else ["- none captured"]

    lines = [
        "[Compacted Working State]",
        "Goal:",
        f"- {_clip(goal_text, 1200) or 'not captured'}",
        "Verified Receipts/Paths:",
        *section(receipt_entries),
        "Errors/Decisions:",
        *section(error_lines),
        "Refs:",
        *section(refs),
    ]
    if notes:
        lines.extend(["Working Notes:", *section(notes)])
    lines.append(f"Messages compacted: {len(middle)}")
    return "\n".join(lines), refs


def compact_mid_turn(
    messages: list[dict],
    *,
    context_window: int,
    keep_recent_rounds: int = 6,
    soft_ratio: float = 0.68,
    hard_ratio: float = 0.82,
) -> tuple[list[dict], dict | None]:
    """Compact an in-progress tool turn when watermark pressure is reached.

    Tier 1 rewrites bulky older tool outputs in place. Tier 2 replaces the
    older middle span with one structured working-state block. Inputs are never
    mutated; the below-watermark fast path returns the original object.
    """
    before_tokens = estimate_tokens(messages)
    window = max(1, int(context_window or 128_000))
    soft_at = int(window * soft_ratio)
    hard_at = int(window * hard_ratio)
    if before_tokens < soft_at:
        return messages, None

    keep_rounds = max(1, int(keep_recent_rounds or 6))
    system_end = _leading_system_end(messages)
    tail_start = _tail_start(messages, keep_rounds)
    goal_index = _goal_index(messages)

    if before_tokens >= hard_at:
        middle = list(messages[system_end:tail_start])
        goal_text = ""
        if 0 <= goal_index < len(messages):
            goal_text = _plain_text(messages[goal_index].get("content"))
            goal_text = _state_goal(goal_text) or goal_text
        summary, refs = _working_state_summary(middle, goal_text)
        compacted = [dict(msg) for msg in messages[:system_end]]
        compacted.append({"role": "user", "content": summary})
        compacted.extend(dict(msg) for msg in messages[tail_start:])
        after_tokens = estimate_tokens(compacted)
        stats = {
            "tier": 2,
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "messages_compacted": len(middle),
            "refs_preserved": refs,
        }
        return compacted, stats

    protected = set(range(system_end)) | set(range(tail_start, len(messages)))
    if 0 <= goal_index < len(messages):
        protected.add(goal_index)
    compacted: list[dict] = []
    refs: list[str] = []
    compacted_count = 0
    for index, msg in enumerate(messages):
        copied = dict(msg)
        text = _plain_text(msg.get("content")) if isinstance(msg, dict) else ""
        if (
            index not in protected
            and isinstance(msg, dict)
            and msg.get("role") == "tool"
            and len(text) > 600
        ):
            msg_refs = _refs(text)
            refs.extend(msg_refs)
            copied["content"] = _compact_tool_body(text, msg_refs)
            compacted_count += 1
        compacted.append(copied)
    after_tokens = estimate_tokens(compacted)
    stats = {
        "tier": 1,
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "messages_compacted": compacted_count,
        "refs_preserved": _unique(refs),
    }
    return compacted, stats


def build_compaction_frame(session: str, stats: dict, summary: str) -> dict:
    """Build the append-only trace payload for a triggered compaction."""
    return {
        "type": "compaction",
        "session": session,
        "tier": stats.get("tier"),
        "summary": summary,
        "before_tokens": stats.get("before_tokens"),
        "after_tokens": stats.get("after_tokens"),
        "messages_compacted": stats.get("messages_compacted"),
        "refs_preserved": list(stats.get("refs_preserved") or []),
    }
