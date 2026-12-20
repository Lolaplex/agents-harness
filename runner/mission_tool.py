"""Mission Cordis verbs backed by the workspace agents-store lane."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .personas import load_persona


class MissionToolError(Exception):
    pass


def _err(msg: str) -> str:
    print(json.dumps({"ok": False, "error": msg}), file=sys.stderr)
    return msg


def _out(payload: Any) -> int:
    print(json.dumps(payload, ensure_ascii=False, default=str))
    return 0


def _ws(workspace_id: str = ""):
    from agents_workspace import Workspace

    clean = (workspace_id or "").strip()
    if not clean:
        return Workspace.from_env()
    from .delegate import _resolve_workspace_id

    return _resolve_workspace_id(clean)


def _open_store(ws):
    try:
        from agents_store.db import connect
        from agents_store.domains import ensure_domains
    except ImportError as exc:
        raise MissionToolError("mission lane requires agents-store") from exc
    try:
        path = Path(ws.store_db)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = connect(path)
        ensure_domains(conn)
        return conn
    except Exception as exc:  # noqa: BLE001
        raise MissionToolError(f"mission store unavailable: {exc}") from exc


def _close(conn) -> None:
    try:
        conn.close()
    except Exception:
        pass


def create_mission_in_workspace(
    *,
    title: str,
    goal: str = "",
    status: str = "active",
    mission_id: str = "",
    workspace_id: str = "",
) -> dict[str, Any]:
    ws = _ws(workspace_id)
    conn = _open_store(ws)
    try:
        from agents_store.mission_store import create_mission

        return create_mission(
            conn,
            title=title,
            goal=goal,
            status=status,
            workspace_id=str(ws.id or ""),
            mission_id=mission_id or None,
            actor="orchestrator",
        )
    except Exception as exc:  # noqa: BLE001
        raise MissionToolError(str(exc)) from exc
    finally:
        _close(conn)


def list_missions_in_workspace(
    *, workspace_id: str = "", include_archived: bool = False
) -> list[dict[str, Any]]:
    ws = _ws(workspace_id)
    conn = _open_store(ws)
    try:
        from agents_store.mission_store import list_missions

        return list_missions(conn, include_archived=include_archived)
    except Exception as exc:  # noqa: BLE001
        raise MissionToolError(str(exc)) from exc
    finally:
        _close(conn)


def require_mission(mission_id: str, *, workspace_id: str = "") -> dict[str, Any]:
    mission_id = str(mission_id or "").strip()
    if not mission_id:
        raise MissionToolError("mission_id must be non-empty")
    ws = _ws(workspace_id)
    conn = _open_store(ws)
    try:
        from agents_store.mission_store import get_mission

        row = get_mission(conn, mission_id)
    except Exception as exc:  # noqa: BLE001
        raise MissionToolError(str(exc)) from exc
    finally:
        _close(conn)
    if row is None:
        raise MissionToolError(f"mission not found: {mission_id}")
    return row


def assign_specialist_to_mission(
    mission_id: str,
    specialist: str,
    *,
    workspace_id: str = "",
) -> dict[str, Any]:
    ws = _ws(workspace_id)
    specialist = str(specialist or "").strip()
    row = load_persona(specialist, ws)
    if row is None:
        raise MissionToolError(f"unknown specialist: {specialist!r}")
    role = str(row.get("role") or "").strip()
    if role not in ("", "specialist"):
        raise MissionToolError(
            f"persona {specialist!r} is not a specialist (role={role!r})"
        )
    conn = _open_store(ws)
    try:
        from agents_store.mission_store import add_participant, get_mission

        mission_id = str(mission_id or "").strip()
        if get_mission(conn, mission_id) is None:
            raise MissionToolError(f"mission not found: {mission_id}")
        result = add_participant(
            conn, mission_id, str(row.get("id") or specialist), actor="orchestrator"
        )
        result["mission"] = get_mission(conn, mission_id)
        return result
    except MissionToolError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise MissionToolError(str(exc)) from exc
    finally:
        _close(conn)


def _mission_id_aliases(value: Any) -> Any:
    """Expose the store's mission_id under the plain id key in CLI payloads."""
    if isinstance(value, list):
        return [_mission_id_aliases(row) for row in value]
    if not isinstance(value, dict):
        return value
    out = dict(value)
    mission_id = str(out.get("mission_id") or "").strip()
    if mission_id and not out.get("id"):
        out["id"] = mission_id
    nested = out.get("mission")
    if isinstance(nested, dict):
        out["mission"] = _mission_id_aliases(nested)
    return out


def cmd_list(args: argparse.Namespace) -> int:
    try:
        rows = list_missions_in_workspace(
            workspace_id=args.workspace_id,
            include_archived=bool(getattr(args, "include_archived", False)),
        )
        ws = _ws(args.workspace_id)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(_err(str(exc)))
    return _out({"ok": True, "workspace": str(ws.id or ""), "missions": _mission_id_aliases(rows)})


def cmd_create(args: argparse.Namespace) -> int:
    try:
        result = create_mission_in_workspace(
            title=args.title,
            goal=args.goal,
            status=args.status,
            mission_id=args.mission_id,
            workspace_id=args.workspace_id,
        )
        ws = _ws(args.workspace_id)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(_err(str(exc)))
    result = _mission_id_aliases(dict(result))
    result.update({"ok": True, "workspace": str(ws.id or "")})
    return _out(result)


def cmd_assign(args: argparse.Namespace) -> int:
    try:
        result = assign_specialist_to_mission(
            args.mission_id,
            args.specialist,
            workspace_id=args.workspace_id,
        )
        ws = _ws(args.workspace_id)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(_err(str(exc)))
    result = _mission_id_aliases(dict(result))
    result.update({"ok": True, "workspace": str(ws.id or "")})
    return _out(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner.mission_tool")
    sub = parser.add_subparsers(dest="action")

    ls = sub.add_parser("list")
    ls.add_argument("--workspace-id", dest="workspace_id", default="")
    ls.add_argument("--include-archived", action="store_true")
    ls.set_defaults(fn=cmd_list)

    cr = sub.add_parser("create")
    cr.add_argument("title")
    cr.add_argument("--goal", default="")
    cr.add_argument("--status", default="active")
    cr.add_argument("--mission-id", dest="mission_id", default="")
    cr.add_argument("--workspace-id", dest="workspace_id", default="")
    cr.set_defaults(fn=cmd_create)

    asg = sub.add_parser("assign")
    asg.add_argument("mission_id")
    asg.add_argument("specialist")
    asg.add_argument("--workspace-id", dest="workspace_id", default="")
    asg.set_defaults(fn=cmd_assign)

    args = parser.parse_args(argv)
    fn = getattr(args, "fn", None)
    if fn is None:
        parser.print_help()
        return 2
    return int(fn(args))


if __name__ == "__main__":
    sys.exit(main())
