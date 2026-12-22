"""Symmetrically opted-in cross-persona workspace digests.

The digest is a privacy boundary, not a messaging shortcut: both personas must
set ``cross_persona_digest: true`` and non-empty ``allow_peers`` lists must
permit each other. Only bounded workspace-scoped status/summary material is
read. Persona notes, persona private memory, user profiles, and host user-plane
files are never inputs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from .personas import list_personas, load_persona

_TRACE_FILES = 2
_TRACE_TAIL_BYTES = 128 * 1024
_TRACE_LINES = 400
_INBOX_FILES = 20
_INBOX_ITEMS = 2
_TRACE_SUMMARY_CHARS = 240
_INBOX_SUMMARY_CHARS = 160
_CONTROL_WS = re.compile(r"\s+")


def _workspace_obj(ws):
    if ws is not None:
        return ws
    try:
        from agents_workspace import Workspace

        return Workspace.from_env()
    except Exception:
        return None


def _persona_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or "").strip()


def _opted_in(row: dict[str, Any]) -> bool:
    return row.get("cross_persona_digest") is True


def _allowed_peers(row: dict[str, Any]) -> set[str] | None:
    peers = row.get("allow_peers")
    if peers in (None, []):
        return None
    if not isinstance(peers, list):
        return set()
    clean = {str(peer).strip() for peer in peers if str(peer).strip()}
    return clean or None


def _permits(row: dict[str, Any], peer_id: str) -> bool:
    peers = _allowed_peers(row)
    return peers is None or peer_id in peers


def eligible_digest_peers(ws, persona_id: str) -> list[dict[str, Any]]:
    """Return same-workspace peers symmetrically opted in with ``persona_id``."""
    ws = _workspace_obj(ws)
    target = load_persona(str(persona_id or ""), ws)
    if not isinstance(target, dict) or not _opted_in(target):
        return []
    target_id = _persona_id(target)
    if not target_id:
        return []
    rows = list_personas(ws)
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        peer_id = _persona_id(row)
        if not peer_id or peer_id.lower() == target_id.lower():
            continue
        if not _opted_in(row):
            continue
        if not _permits(target, peer_id) or not _permits(row, target_id):
            continue
        out.append(dict(row))
    return out


def _clean_text(value: Any) -> str:
    return _CONTROL_WS.sub(" ", str(value or "")).strip()


def _clip(text: str, max_chars: int) -> str:
    if max_chars < 1:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars == 1:
        return "…"
    return text[: max_chars - 1].rstrip() + "…"


def _tail_lines(path: Path, *, max_bytes: int = _TRACE_TAIL_BYTES, max_lines: int = _TRACE_LINES) -> list[str]:
    try:
        size = path.stat().st_size
        start = max(0, size - max_bytes)
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(max_bytes)
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if start and lines:
        lines = lines[1:]
    return lines[-max_lines:]


def _trace_files(root: Path) -> list[Path]:
    try:
        files = [path for path in root.glob("*.jsonl") if path.is_file()]
    except OSError:
        return []
    return sorted(files, key=lambda path: path.name, reverse=True)[:_TRACE_FILES]


def _first_content_line(value: str) -> str:
    for line in str(value or "").splitlines():
        clean = _clean_text(line)
        if clean:
            return clean
    return _clean_text(value)


def _trace_summaries(ws, persona_ids: set[str]) -> dict[str, str]:
    """Newest assistant line per persona from bounded workspace trace tails."""
    if ws is None or not persona_ids:
        return {}
    try:
        root = Path(ws.traces)
    except Exception:
        return {}
    ws_id = str(getattr(ws, "id", "") or "")
    found: dict[str, str] = {}
    for path in _trace_files(root):
        for line in reversed(_tail_lines(path)):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict) or event.get("type") != "message":
                continue
            meta = event.get("metadata")
            if not isinstance(meta, dict):
                continue
            persona = str(meta.get("persona") or "").strip()
            if persona not in persona_ids or persona in found:
                continue
            if ws_id and meta.get("workspace") and str(meta.get("workspace")) != ws_id:
                continue
            if str(meta.get("role") or "").lower() != "assistant":
                continue
            content = meta.get("content") or meta.get("prompt") or ""
            if not isinstance(content, str):
                continue
            summary = _clip(_first_content_line(content), _TRACE_SUMMARY_CHARS)
            if summary:
                found[persona] = summary
            if len(found) == len(persona_ids):
                return found
    return found


def _task_sort_key(item: tuple[float, dict[str, Any]]) -> tuple[str, float]:
    mtime, task = item
    return str(task.get("created_at") or ""), mtime


def _inbox_summaries(ws, persona_id: str) -> list[str]:
    """Bounded recent workspace inbox status/summary lines for one persona."""
    if ws is None:
        return []
    try:
        inbox = Path(ws.personas) / persona_id / "inbox"
        if not inbox.is_dir():
            return []
        paths = [path for path in inbox.glob("*.json") if path.is_file()]
    except OSError:
        return []

    def mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    rows: list[tuple[float, dict[str, Any]]] = []
    for path in sorted(paths, key=mtime, reverse=True)[:_INBOX_FILES]:
        try:
            task = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(task, dict):
            rows.append((mtime(path), task))
    rows.sort(key=_task_sort_key, reverse=True)

    summaries: list[str] = []
    for _mtime, task in rows[:_INBOX_ITEMS]:
        status = _clean_text(task.get("status") or "open") or "open"
        mode = _clean_text(task.get("mode") or "")
        label = "inbox " + status + (f" {mode}" if mode else "")
        text = _clean_text(task.get("reply_summary") or task.get("title") or "")
        if text:
            text = _clip(text, _INBOX_SUMMARY_CHARS)
            summaries.append(f"{label}: {text}")
        else:
            summaries.append(label)
    return summaries


def _escape_bounded(text: str, max_chars: int) -> str:
    """XML-escape and cap without splitting entities or the ellipsis."""
    if max_chars < 1:
        return ""
    if len(escape(text)) <= max_chars:
        return escape(text)
    if max_chars == 1:
        return "…"
    budget = max_chars - 1
    parts: list[str] = []
    used = 0
    for char in text:
        encoded = escape(char)
        if used + len(encoded) > budget:
            break
        parts.append(encoded)
        used += len(encoded)
    return "".join(parts) + "…"


def _peer_block(row: dict[str, Any], body: str) -> str:
    peer_id = _clean_text(row.get("id"))[:80]
    name = _clean_text(row.get("name") or peer_id)[:80]
    return f"<peer id={quoteattr(peer_id)} name={quoteattr(name)}>{body}</peer>"


def build_cross_persona_digest(
    ws,
    persona_id: str,
    *,
    max_peers: int = 5,
    max_chars_per_peer: int = 400,
) -> str:
    """Build a bounded peer digest, or ``""`` when strict opt-in has no peers."""
    if max_peers < 1 or max_chars_per_peer < 1:
        return ""
    ws = _workspace_obj(ws)
    peers = eligible_digest_peers(ws, persona_id)
    if not peers:
        return ""
    peers = peers[:max_peers]
    peer_ids = {_persona_id(row) for row in peers if _persona_id(row)}
    try:
        traces = _trace_summaries(ws, peer_ids)
    except Exception:
        traces = {}

    blocks: list[str] = []
    for row in peers:
        peer_id = _persona_id(row)
        lines: list[str] = []
        if traces.get(peer_id):
            lines.append("recent: " + traces[peer_id])
        try:
            lines.extend(_inbox_summaries(ws, peer_id))
        except Exception:
            pass
        if not lines:
            lines.append("no recent workspace summary")
        body = _escape_bounded("\n".join(lines), max_chars_per_peer)
        blocks.append(_peer_block(row, body))
    if not blocks:
        return ""
    inner = "\n".join(blocks)
    return (
        '<peer_persona_digest scope="workspace" symmetrical_opt_in="true">\n'
        f"{inner}\n"
        "</peer_persona_digest>"
    )
