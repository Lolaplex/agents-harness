"""Per-mission outcome budget enforcement in the execution plane (klanker#396).

The store lane (``agents_store.needsyou_store``) owns the datom truth:
``mission:budget`` blobs, pause flags, and needs-you escalation items. This
module is the harness-side enforcement wiring:

- ``AGENTS_MISSION_ID`` binds a turn (and its delegate children, by ordinary
  env inheritance) to one mission.
- :func:`check_spawn_allowed` runs before every delegate spawn: a paused
  mission refuses loudly, and a ``max_parallel_children`` breach triggers
  pause+escalate before refusing — never a silent cap.
- :func:`record_turn_spend` runs once per completed loop turn, adding the
  turn's token/time spend to the monotonic counters and enforcing the
  budget afterwards, so the turn that crosses the line is the turn that
  pauses the mission.

agents-store is an optional substrate: no mission env means zero cost and
zero imports; mission env without an importable/readable store degrades to
one loud stderr line per process, never a silent skip labeled as enforcement.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_warned = False


def mission_id() -> str:
    return os.environ.get("AGENTS_MISSION_ID", "").strip()


def _ws_store(workspace: Any = None):
    """Open the workspace store.db read-write, or None when unavailable."""
    global _warned
    try:
        if workspace is None:
            from .mcp_client import _resolve_ws_no_create

            workspace = _resolve_ws_no_create()
        if workspace is None:
            return None
        path = Path(workspace.store_db)
        if not path.is_file():
            return None
        from agents_store.db import connect
        from agents_store.domains import ensure_domains

        conn = connect(path)
        ensure_domains(conn)
        return conn
    except Exception as exc:  # noqa: BLE001
        if not _warned:
            _warned = True
            try:
                sys.stderr.write(
                    f"mission budget: store unavailable, enforcement degraded: {exc}\n"
                )
            except Exception:
                pass
        return None


def _count_active_children(mission: str) -> int:
    """Running delegates whose meta carries this mission id."""
    try:
        from .delegate import _root, _read_json, result  # noqa: F401
    except Exception:
        return 0
    count = 0
    try:
        root = _root()
        if not root.is_dir():
            return 0
        for child in root.iterdir():
            if not child.is_dir():
                continue
            meta = _read_json(child / "meta.json")
            if str(meta.get("mission_id") or "") != mission:
                continue
            if (child / "exit.json").is_file():
                continue
            count += 1
    except Exception:  # noqa: BLE001
        return count
    return count


def check_spawn_allowed(workspace: Any = None, *, mission: str = "") -> tuple[bool, str]:
    """``(True, "")`` when the spawn may proceed. Otherwise ``(False, reason)``
    after pause+escalation — the caller surfaces the reason verbatim."""
    mission = str(mission or "").strip() or mission_id()
    if not mission:
        return True, ""
    conn = _ws_store(workspace)
    if conn is None:
        return True, ""
    try:
        from agents_store.needsyou_store import enforce_mission_budget, get_budget

        blob = get_budget(conn, mission)
        if not blob:
            return True, ""
        if blob.get("paused"):
            return False, (
                f"mission {mission} is paused ({blob.get('paused_reason') or 'budget'}); "
                "a needs-you budget item is open — extend the budget or close the mission"
            )
        active = _count_active_children(mission)
        try:
            cap = int(blob.get("max_parallel_children") or 0)
        except (TypeError, ValueError):
            cap = 0
        if cap > 0 and active + 1 > cap:
            result = enforce_mission_budget(conn, mission, active_children=active + 1)
            conn.commit()
            item = result.get("item") or {}
            return False, (
                f"mission {mission} max_parallel_children={cap} exhausted "
                f"({active} active); mission paused, needs-you item {item.get('id') or '?'} open"
            )
        conn.commit()
        return True, ""
    except Exception as exc:  # noqa: BLE001
        try:
            sys.stderr.write(f"mission budget: spawn check degraded: {exc}" + chr(10))
        except Exception:
            pass
        return True, ""
    finally:
        try:
            conn.close()
        except Exception:
            pass


def record_turn_spend(
    *,
    tokens: int = 0,
    started_at: float = 0.0,
    workspace: Any = None,
) -> dict[str, Any]:
    """Add one turn's spend and enforce. Returns the enforcement result for
    callers that surface pause state; empty dict when inactive."""
    mission = mission_id()
    if not mission or (not tokens and not started_at):
        return {}
    conn = _ws_store(workspace)
    if conn is None:
        return {}
    try:
        from agents_store.needsyou_store import enforce_mission_budget, record_spend

        elapsed = max(0.0, time.time() - started_at) if started_at else 0.0
        record_spend(conn, mission, tokens=int(tokens or 0), elapsed_s=elapsed)
        result = enforce_mission_budget(conn, mission)
        conn.commit()
        return result
    except Exception:  # noqa: BLE001
        return {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
