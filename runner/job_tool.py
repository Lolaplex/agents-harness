"""Job Cordis verbs: mission-aware dispatch plus delegate lifecycle control."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

from . import delegate
from .personas import load_persona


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
    return delegate._resolve_workspace_id(clean)


def _validated_specialist(ws, specialist: str) -> dict[str, Any] | None:
    specialist = str(specialist or "").strip()
    if not specialist:
        return None
    row = load_persona(specialist, ws)
    if row is None:
        raise delegate.DelegateError(f"unknown specialist: {specialist!r}", code=2)
    role = str(row.get("role") or "").strip()
    if role not in ("", "specialist"):
        raise delegate.DelegateError(
            f"persona {specialist!r} is not a specialist (role={role!r})", code=2
        )
    return row


def cmd_dispatch(args: argparse.Namespace) -> int:
    task = str(args.task or "").strip()
    if not task:
        raise SystemExit(_err("job dispatch requires a non-empty task"))
    mission_id = str(args.mission_id or "").strip()
    title = str(args.title or "").strip()
    reasoning = str(getattr(args, "reasoning", "") or "").strip()
    try:
        ws = _ws(args.workspace_id)
        row = _validated_specialist(ws, args.specialist)
        if mission_id:
            from .mission_tool import require_mission

            require_mission(mission_id, workspace_id=args.workspace_id)
        dispatch_cmd = os.environ.get("AGENTS_SPECIALIST_DISPATCH_CMD", "").strip()
        if dispatch_cmd:
            dispatch_task = task
            workdir = str(args.workdir or "").strip()
            if workdir:
                dispatch_task += f"\nWorking directory: {workdir}"
            from . import specialist_tool

            specialist = str(args.specialist or "").strip() or "helper"
            return specialist_tool._dispatch_external(
                dispatch_cmd,
                specialist,
                dispatch_task,
                str(args.workspace_id or "").strip(),
                mission_id=mission_id,
                title=title,
                provider=str(args.provider or ""),
                model=str(args.model or ""),
                reasoning=reasoning,
            )
        extra_env = {"AGENTS_ORCHESTRATOR_MODE": "0"}
        if mission_id:
            extra_env["AGENTS_MISSION_ID"] = mission_id
        spawned = delegate.spawn(
            task,
            provider=args.provider,
            model=args.model,
            reasoning=reasoning,
            persona=str(row.get("id") if row else ""),
            workdir=args.workdir,
            workspace_id=args.workspace_id,
            extra_env=extra_env,
            mission_id=mission_id,
            title=title,
        )
        if mission_id and row is not None:
            try:
                from .mission_tool import assign_specialist_to_mission

                assign_specialist_to_mission(
                    mission_id,
                    str(row.get("id") or args.specialist),
                    workspace_id=args.workspace_id,
                )
            except Exception:
                delegate.cancel(spawned["id"])
                raise
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(_err(str(exc)))
    return _out(
        {
            "ok": True,
            "job": spawned["id"],
            "delegate": spawned["id"],
            "session": spawned.get("session") or "",
            "state": spawned.get("state") or "running",
            "specialist": str(row.get("id") if row else ""),
            "mission_id": mission_id,
            "title": title,
            "workspace": str(ws.id or ""),
        }
    )


def _external_job_cmd(action: str, job_id: str = "") -> int | None:
    """Run the replacement job-control command, or return None when unset.

    The seam owns non-delegate ids completely: its stdout JSON object is
    proxied without wrapping, and every failure is loud with no fallback.
    """
    template = os.environ.get("AGENTS_JOB_CMD", "").strip()
    clean_id = str(job_id or "").strip()
    if not template or clean_id.startswith("dlg_"):
        return None
    from .specialist_tool import _parse_dispatch_cmd

    argv = _parse_dispatch_cmd(template) + [action]
    if clean_id:
        argv.append(clean_id)
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(_err(f"job cmd failed: {exc}"))
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()
        raise SystemExit(
            _err(
                f"job cmd exited {proc.returncode}"
                + (f": {detail}" if detail else "")
            )
        )
    stdout = (proc.stdout or "").strip()
    try:
        payload = json.loads(stdout)
    except ValueError:
        raise SystemExit(_err("job cmd stdout is not one JSON object"))
    if not isinstance(payload, dict):
        raise SystemExit(_err("job cmd stdout is not one JSON object"))
    sys.stdout.write(proc.stdout or "")
    return 0


def _job_payload(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["job"] = out.get("id")
    return out


def cmd_status(args: argparse.Namespace) -> int:
    external = _external_job_cmd("status", args.job_id)
    if external is not None:
        return external
    try:
        row = delegate.status(args.job_id)
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    return _out({"ok": True, "job": _job_payload(row)})


def cmd_list(args: argparse.Namespace) -> int:
    external = _external_job_cmd("list")
    if external is not None:
        return external
    rows = [_job_payload(row) for row in delegate.list_runs().get("delegates", [])]
    return _out({"ok": True, "jobs": rows})


def cmd_cancel(args: argparse.Namespace) -> int:
    external = _external_job_cmd("cancel", args.job_id)
    if external is not None:
        return external
    try:
        row = delegate.cancel(args.job_id)
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    return _out({"ok": True, "job": _job_payload(row)})


def cmd_steer(args: argparse.Namespace) -> int:
    if os.environ.get("AGENTS_JOB_CMD", "").strip() and not str(args.job_id or "").startswith("dlg_"):
        raise SystemExit(
            _err("use specialist.delegate with continue_task to give a finished job another round")
        )
    try:
        row = delegate.steer(args.job_id, args.text, actor=args.actor)
    except delegate.DelegateError as exc:
        raise SystemExit(_err(str(exc)))
    return _out({"ok": True, "job": _job_payload(row)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner.job_tool")
    sub = parser.add_subparsers(dest="action")

    dp = sub.add_parser("dispatch")
    dp.add_argument("task")
    dp.add_argument("--specialist", default="")
    dp.add_argument("--mission-id", dest="mission_id", default="")
    dp.add_argument("--title", default="")
    dp.add_argument("--workspace-id", dest="workspace_id", default="")
    dp.add_argument("--provider", default="")
    dp.add_argument("--model", default="")
    dp.add_argument("--workdir", default="")
    dp.add_argument(
        "--reasoning",
        default="",
        choices=("low", "medium", "high", "xhigh", "max"),
    )
    dp.set_defaults(fn=cmd_dispatch)

    st = sub.add_parser("status")
    st.add_argument("job_id")
    st.set_defaults(fn=cmd_status)

    ls = sub.add_parser("list")
    ls.set_defaults(fn=cmd_list)

    cc = sub.add_parser("cancel")
    cc.add_argument("job_id")
    cc.set_defaults(fn=cmd_cancel)

    sr = sub.add_parser("steer")
    sr.add_argument("job_id")
    sr.add_argument("text")
    sr.add_argument("--actor", default="orchestrator")
    sr.set_defaults(fn=cmd_steer)

    args = parser.parse_args(argv)
    fn = getattr(args, "fn", None)
    if fn is None:
        parser.print_help()
        return 2
    return int(fn(args))


if __name__ == "__main__":
    sys.exit(main())
