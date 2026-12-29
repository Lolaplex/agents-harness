"""agents-harness — Declarative Scheduled Flow Executor

Strictly layered, stdlib-only runner for local agent services.
Reads declarative manifests from runner/schedules/*.json, invokes verified CLIs,
records exit codes, and appends structured JSONL logs.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents_workspace import Workspace, allowed_roots

from .redact import redact_tool_output
from .shell_git import refuse_terminal_git

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCHEDULES_DIR = Path(__file__).parent / "schedules"


def _default_log_file() -> Optional[Path]:
    repo_root = Path(__file__).parent.parent
    if (repo_root / ".git").is_dir():
        return repo_root / "logs" / "runner.jsonl"
    return None


DEFAULT_LOG_FILE = _default_log_file()

# Trace records stay small. Model- and user-visible text uses a larger cap.
TRACE_TAIL_CHARS = 1000
DEFAULT_TOOL_OUTPUT_MAX = 32768


def tool_output_max() -> int:
    """Character cap for the first page of tool text shown to a model.

    ``AGENTS_TOOL_OUTPUT_MAX`` overrides workspace config ``tool_output_max``,
    which overrides the default. A non-integer or a negative value falls back
    to the default. Zero is a real cap.
    """
    from .settings import int_setting

    return int_setting(
        "AGENTS_TOOL_OUTPUT_MAX",
        "tool_output_max",
        DEFAULT_TOOL_OUTPUT_MAX,
        minimum=0,
    )


def clip_tool_output(text: str, limit: int | None = None) -> str:
    """Return ``text`` unchanged when it fits, else head + marker + tail.

    The marker is ``[... N chars omitted ...]`` with ``N`` the exact number of
    characters removed from the middle. The result is at most ``limit``
    characters when the cap can hold the marker.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    cap = tool_output_max() if limit is None else limit
    try:
        cap = int(cap)
    except (TypeError, ValueError):
        cap = DEFAULT_TOOL_OUTPUT_MAX
    if cap < 0:
        cap = DEFAULT_TOOL_OUTPUT_MAX
    if len(text) <= cap:
        return text
    if cap == 0:
        return ""

    def _marker(omitted: int) -> str:
        return f"[... {omitted} chars omitted ...]"

    omitted = max(1, len(text) - cap)
    for _ in range(8):
        keep = cap - len(_marker(omitted))
        if keep < 0:
            keep = 0
        next_omitted = len(text) - keep
        if next_omitted < 1:
            next_omitted = len(text)
        if next_omitted == omitted:
            break
        omitted = next_omitted

    marker = _marker(omitted)
    if len(marker) > cap:
        return marker[:cap]

    keep = cap - len(marker)
    head_len = keep // 2
    tail_len = keep - head_len
    omitted = len(text) - head_len - tail_len
    marker = _marker(omitted)
    while head_len + tail_len + len(marker) > cap and head_len + tail_len > 0:
        if tail_len > head_len and tail_len > 0:
            tail_len -= 1
        elif head_len > 0:
            head_len -= 1
        else:
            tail_len -= 1
        omitted = len(text) - head_len - tail_len
        marker = _marker(max(omitted, 0))

    head = text[:head_len]
    tail = text[-tail_len:] if tail_len else ""
    return head + marker + tail


def present_job_result(record: Dict[str, Any]) -> Dict[str, Any]:
    """Copy a job record for a model or a user.

    Full ``stdout`` and ``stderr`` are not included. Those strings are paged
    into the tail fields. A paged field keeps a ``<page .../>`` line so
    ``read_content`` can load the next page. The trace record written by
    ``execute_job`` is separate and still holds only the short tail.
    """
    from .retrieve import annotate_clip

    out = dict(record)
    stdout = out.pop("stdout", None)
    stderr = out.pop("stderr", None)
    if isinstance(stdout, str):
        out["stdout_tail"] = annotate_clip(stdout)
    if isinstance(stderr, str):
        out["stderr_tail"] = annotate_clip(stderr)
    return out


def _trace_tail(text: str) -> str:
    if not text:
        return ""
    return text[-TRACE_TAIL_CHARS:]


def _schedule_dirs() -> list[Path]:
    dirs: list[Path] = []
    bundled = os.environ.get("AGENTS_BUNDLED_SCHEDULES", "1").strip().lower()
    if bundled not in ("0", "false", "no", "off"):
        dirs.append(SCHEDULES_DIR)
    overlay = Workspace.from_env().schedules
    if overlay.resolve() not in {d.resolve() for d in dirs}:
        dirs.append(overlay)
    return dirs


def list_schedules(schedules_dir: Path | None = None) -> List[Dict[str, Any]]:
    if schedules_dir is not None:
        dirs = [schedules_dir]
    else:
        dirs = _schedule_dirs()
    seen: dict[str, Dict[str, Any]] = {}
    for folder in dirs:
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.json")):
            if p.name in ("tick-state.json", "enabled.json"):
                continue
            try:
                row = load_manifest(p)
                seen[str(row["name"])] = row
            except Exception as e:
                print(f"[!] Error loading {p.name}: {e}", file=sys.stderr)
    return list(seen.values())


def traces_dir() -> Path:
    """Cordis job-log directory. Same resolution as agents-traces."""
    return Workspace.from_env().traces


def traces_logging_enabled() -> bool:
    """Match agents-traces interceptor: env set, or default dir already exists."""
    if os.environ.get("AGENTS_TRACES_DIR", "").strip():
        return True
    return traces_dir().is_dir()


def verb_to_argv(verb: str, extra_argv: List[str] | None = None) -> List[str]:
    """Parse a Cordis verb into an argv list. Never uses a shell."""
    parts = shlex.split(str(verb), posix=True)
    if parts and parts[0] in ("python", "python3", "py"):
        parts[0] = sys.executable
    if extra_argv:
        parts.extend(str(a) for a in extra_argv)
    return parts


def load_manifest(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for required in ("name", "verb", "cadence", "rests_on"):
        if required not in data:
            raise ValueError(f"Manifest {path.name} missing required field: '{required}'")
    data.setdefault("expected_exit", 0)
    data.setdefault("timeout_sec", 60)
    data.setdefault("cwd", None)
    data["_source_file"] = str(path)
    return data


_ESCAPE = "path escapes workspace root"


def _flag(name: str) -> bool:
    """Boolean config: ``1``, ``true``, ``yes``, or ``on``. Anything else is off."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _flag_alias(new: str, old: str) -> bool:
    if _flag(new):
        return True
    if os.environ.get(old, "").strip():
        import warnings
        warnings.warn(
            f"{old} is deprecated; use {new} (alias removed after one release)",
            DeprecationWarning,
            stacklevel=3,
        )
        return _flag(old)
    return False


def _lock_on() -> bool:
    return _flag_alias("AGENTS_WORKDIR_LOCK", "AGENTS_WORKSPACE_LOCK")


def workdir_root() -> Path | None:
    """Resolved workdir root when the lock is on, else None.

    ``AGENTS_WORKDIR`` only says where work happens. The boundary is
    enforced only when ``AGENTS_WORKDIR_LOCK`` is truthy, so a host that
    sets a working directory is never confined by accident.
    """
    if not _lock_on():
        return None
    path = Workspace.from_env().workdir
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError):
        return path


def _path_key(path: Path) -> str:
    try:
        text = os.path.normcase(os.path.normpath(str(path.expanduser().resolve(strict=False))))
    except (OSError, RuntimeError):
        return ""
    for prefix in ("\\\\?\\unc\\", "\\\\?\\"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    return text


def _under(root: Path, path: Path) -> bool:
    root_s = _path_key(root)
    child_s = _path_key(path)
    if not root_s or not child_s:
        return False
    if child_s == root_s:
        return True
    prefix = root_s if root_s.endswith(os.sep) else root_s + os.sep
    return child_s.startswith(prefix)


def _internal_roots() -> list[Path]:
    """Dirs the workspace lock must not treat as escapes.

    Canonical list lives in ``agents_workspace.allowed_roots`` (ws tree,
    host infra, env-listed dirs, allow list). Host memory/skills do not
    exist — they are never allowed (D-host-layer).
    """
    return allowed_roots(Workspace.from_env())


def _permitted(path: Path, root: Path) -> bool:
    if _under(root, path):
        return True
    for base in _internal_roots():
        if _under(base, path):
            return True
    return False


def _denied_root_paths() -> list[Path]:
    """``denied_paths`` for the active workspace, empty when unresolvable."""
    try:
        from agents_workspace import denied_paths

        return list(denied_paths(Workspace.from_env()))
    except Exception:
        return []


def refuse_workspace(cwd: str | Path | None, root: Path | None = None) -> str | None:
    """Refuse a working directory that resolves outside the locked workspace.

    ``denied_paths`` (host secrets, keys, pending approvals, ws members,
    control-plane files) are refused always — even when the lock is off and
    even when ``ws.dir`` or ``host.run`` sits inside the allowed roots. Only
    the directory the engine hands to a verb is checked. A verb's own
    arguments are the verb's business: the terminal already confines every
    path it resolves, and guessing which argument is a path refused ordinary
    text such as a branch name or a date.
    """
    if cwd is None or not str(cwd).strip():
        return None
    candidate = Path(str(cwd)).expanduser()
    for denied in _denied_root_paths():
        if _under(denied, candidate):
            return _ESCAPE
    if root is None:
        root = workdir_root()
    if root is None:
        return None
    if not _permitted(candidate, root):
        return _ESCAPE
    return None


_INPROC_TERMINAL_SUBCMDS = frozenset({"list", "read", "grep", "search", "stat", "write", "edit"})


def _try_inproc_terminal(
    cmd: list[str],
    cwd: Path | str | None,
    job_env: dict[str, str] | None,
) -> tuple[int, str, str] | None:
    """Fast in-process dispatch for confined agents_terminal file commands.

    Avoids spawning a ~580ms cold Python interpreter for every single read,
    list, grep, stat, write, or edit while keeping the exact same workspace
    jail, policy checks, and stdout/stderr wire format. Returns ``None`` to
    fall back to subprocess whenever stdin flags, remote/container drivers,
    custom python executables, or unsupported commands are involved.
    """
    if os.environ.get("AGENTS_INPROC_TERMINAL", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    if len(cmd) < 4 or cmd[1] != "-m" or cmd[2] != "agents_terminal":
        return None
    if Path(cmd[0]).resolve() != Path(sys.executable).resolve():
        return None
    argv = list(cmd[3:])
    if not argv or argv[0] not in _INPROC_TERMINAL_SUBCMDS:
        return None
    if "--stdin" in argv or "--stdin-json" in argv or "--help-json" in argv or "-h" in argv or "--help" in argv:
        return None
    env = job_env or os.environ
    driver = str(env.get("AGENTS_TERMINAL_DRIVER") or "").strip().lower()
    if driver in ("openshell", "ssh"):
        return None
    try:
        from agents_terminal.__main__ import build_parser
        from agents_terminal.mutate import edit_file, format_edit, format_write, write_file
        from agents_terminal.policy import refuse_workspace as term_refuse_workspace
        from agents_terminal.readonly import (
            ReadonlyError,
            format_grep,
            format_list,
            format_read,
            format_stat,
            grep_files,
            list_directory,
            read_file,
            stat_path,
        )
    except ImportError:
        return None

    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return (code, "", f"invalid arguments for agents_terminal {argv[0]}")

    root_raw = str(env.get("AGENTS_WORKDIR") or "").strip()
    root = Path(root_raw).expanduser().resolve(strict=False) if root_raw else (Path(cwd).resolve(strict=False) if cwd else Path.cwd().resolve(strict=False))
    denial = term_refuse_workspace(root, ())
    if denial:
        return (1, "", denial)

    # The same rule as the terminal's own command line.
    outside = bool(str(env.get("AGENTS_WORKSPACE") or "").strip()) and not (
        _lock_on() or str(env.get("AGENTS_WORKDIR_LOCK") or "").strip().lower() in ("1", "true", "yes", "on")
    )
    command = getattr(args, "command", None)
    as_json = bool(getattr(args, "json", False))

    try:
        if command == "list":
            payload = list_directory(root, args.path, allow_outside=outside)
            text = format_list(payload)
        elif command == "read":
            payload = read_file(root, args.path, offset=args.offset, limit=args.limit, allow_outside=outside)
            text = format_read(payload)
        elif command in ("grep", "search"):
            payload = grep_files(
                root,
                args.pattern,
                args.path,
                glob=args.glob,
                literal=args.literal,
                ignore_case=args.ignore_case,
                max_matches=args.max_matches,
                allow_outside=outside,
            )
            text = format_grep(payload)
        elif command == "stat":
            payload = stat_path(root, args.path, allow_outside=outside)
            text = format_stat(payload)
        elif command == "write":
            if args.content is None:
                return (2, "", "write requires exactly one of --content or --stdin")
            payload = write_file(root, args.path, args.content, create_only=args.create_only, allow_outside=outside)
            text = format_write(payload)
        elif command == "edit":
            if args.old is None or args.new is None:
                return (2, "", "edit requires --old and --new, or --stdin-json")
            payload = edit_file(root, args.path, old=args.old, new=args.new, replace_all=args.replace_all, allow_outside=outside)
            text = format_edit(payload)
        else:
            return None
    except ReadonlyError as exc:
        return (exc.code, "", exc.message)
    except (OSError, RuntimeError, ValueError) as exc:
        return (1, "", str(exc))

    truncated = bool(payload.get("truncated")) if isinstance(payload, dict) else False
    out = json.dumps(payload, indent=2, ensure_ascii=False) + "\n" if as_json else text
    err = "truncated\n" if (not as_json and truncated) else ""
    return (0, out, err)


def _tool_env(
    ws: "Workspace",
    manifest: Dict[str, Any],
    *,
    inherit_persona: bool = False,
) -> dict[str, str]:
    persona = str(
        manifest.get("persona")
        or (os.environ.get("AGENTS_PERSONA") if inherit_persona else "")
        or ""
    ).strip()
    extra_allow = manifest.get("extra_allow")
    allow = (
        [str(k) for k in extra_allow]
        if isinstance(extra_allow, (list, tuple, set))
        else ()
    )
    env = ws.env(role="tool", persona=persona, extra_allow=allow)
    # Session bind env stays host-side; a manifest re-admits it via
    # extra_allow only when it must forward it to a spawned child turn.
    for key in ("AGENTS_SESSION_BIND_CMD", "AGENTS_PARENT_SESSION"):
        if key not in allow:
            env.pop(key, None)
    mod_env = manifest.get("env")
    if isinstance(mod_env, dict):
        for k, v in mod_env.items():
            key = str(k).strip()
            if not key:
                continue
            if v is None:
                env.pop(key, None)
            else:
                env[key] = str(v)
    return env


def execute_job(
    manifest: Dict[str, Any],
    log_path: Optional[Path] = DEFAULT_LOG_FILE,
    extra_argv: Optional[List[str]] = None,
    workspace: "Workspace | None" = None,
) -> Dict[str, Any]:
    name = manifest["name"]
    verb = manifest["verb"]
    expected_exit = manifest.get("expected_exit", 0)
    timeout_sec = manifest.get("timeout_sec", 60)
    cwd = manifest.get("cwd")
    extra_argv = [str(a) for a in extra_argv] if extra_argv else None

    start_time = time.time()
    iso_timestamp = datetime.now(timezone.utc).isoformat()

    workspace_ref = str(manifest.get("workspace") or "").strip()
    job_env = None
    job_root = None
    job_workspace = None
    workspace_error = ""
    if workspace is not None:
        # Explicit object: child env comes straight from it, no re-resolve.
        job_workspace = workspace
        job_env = _tool_env(workspace, manifest)
        if _lock_on():
            job_root = workspace.workdir.resolve(strict=False)
    elif workspace_ref:
        from agents_workspace import Workspace

        ws = Workspace.resolve(workspace_ref)
        if ws is None:
            workspace_error = f"unknown workspace: {workspace_ref}"
        else:
            job_workspace = ws
            job_env = _tool_env(ws, manifest)
            if _lock_on():
                job_root = ws.workdir.resolve(strict=False)
    else:
        from agents_workspace import Workspace

        job_workspace = Workspace.from_env()
        job_env = _tool_env(job_workspace, manifest, inherit_persona=True)

    print(f"[*] Running '{name}' (rests on: {manifest['rests_on']})...", file=sys.stderr)
    print(f"    CMD: {verb}" + (f" {extra_argv}" if extra_argv else ""), file=sys.stderr)

    status = "SUCCESS"
    exit_code = -1
    stdout_text = ""
    stderr_text = ""
    artifact_refs: list[dict[str, Any]] = []

    try:
        cmd = verb_to_argv(verb, extra_argv)
        refusal = (
            workspace_error
            or refuse_workspace(cwd, job_root)
            or refuse_terminal_git(cmd, cwd, job_env, job_workspace)
        )
        if refusal:
            status = "ERROR"
            exit_code = 1
            stderr_text = refusal
            print(f"[-] '{name}' ERROR: {refusal}", file=sys.stderr)
        else:
            inproc = _try_inproc_terminal(cmd, cwd, job_env)
            if inproc is not None:
                exit_code, raw_stdout_full, raw_stderr_full = inproc
            else:
                proc = subprocess.run(
                    cmd,
                    shell=False,
                    capture_output=True,
                    encoding="utf-8", errors="replace",
                    timeout=timeout_sec,
                    cwd=cwd,
                    env=job_env,
                )
                exit_code = proc.returncode
                raw_stdout_full = proc.stdout
                raw_stderr_full = proc.stderr
            raw_stdout = raw_stdout_full.strip()
            if job_workspace is not None and raw_stdout:
                try:
                    from .artifacts import ARTIFACT_MARKER, extract_cli_artifacts

                    if ARTIFACT_MARKER in raw_stdout:
                        raw_stdout, artifact_refs = extract_cli_artifacts(
                            raw_stdout,
                            ws=job_workspace,
                            module=name,
                            tool=name,
                            session=os.environ.get("AGENTS_SESSION_ID", ""),
                            run=str(manifest.get("run") or os.environ.get("AGENTS_RUN_ID", "")),
                        )
                except Exception as exc:
                    print(f"[!] '{name}' artifact extraction failed: {exc}", file=sys.stderr)
            stdout_text = redact_tool_output(raw_stdout)
            stderr_text = redact_tool_output(raw_stderr_full.strip())

            if exit_code != expected_exit:
                status = "FAILED"
                print(f"[-] '{name}' FAILED: expected exit {expected_exit}, got {exit_code}", file=sys.stderr)
                if stderr_text:
                    print(f"    STDERR: {stderr_text[:500]}", file=sys.stderr)
            else:
                print(
                    f"[+] '{name}' OK (exit {exit_code}) in {time.time() - start_time:.2f}s",
                    file=sys.stderr,
                )

    except subprocess.TimeoutExpired:
        status = "TIMEOUT"
        print(f"[-] '{name}' TIMEOUT after {timeout_sec}s", file=sys.stderr)
    except Exception as e:
        status = "ERROR"
        stderr_text = redact_tool_output(str(e))
        print(f"[-] '{name}' ERROR: {stderr_text}", file=sys.stderr)

    duration_ms = (time.time() - start_time) * 1000.0
    record = {
        "timestamp": iso_timestamp,
        "job": name,
        "verb": verb,
        "rests_on": manifest["rests_on"],
        "cadence": manifest["cadence"],
        "status": status,
        "exit_code": exit_code,
        "expected_exit": expected_exit,
        "duration_ms": round(duration_ms, 2),
        "stdout_tail": _trace_tail(stdout_text),
        "stderr_tail": _trace_tail(stderr_text),
        "extra_argv": extra_argv or [],
    }
    if artifact_refs:
        record["artifacts"] = artifact_refs

    # Local repo log, plus user-agent traces when enabled (env or existing dir).
    # The log keeps the short tail only. Callers receive the full strings too.
    append_log(record, log_path)
    if traces_logging_enabled():
        append_log(record, traces_dir() / "runner.jsonl")

    returned = dict(record)
    returned["stdout"] = stdout_text
    returned["stderr"] = stderr_text
    return returned


def append_log(record: Dict[str, Any], path: Optional[Path]) -> None:
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    try:
        from . import __version__
        from .updates import check_for_updates

        check_for_updates("agents-harness", __version__)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="agents-harness declarative scheduled flow runner")
    parser.add_argument("--list", action="store_true", help="List all discovered schedule manifests")
    parser.add_argument("--validate", action="store_true", help="Validate manifest syntax and requirements")
    parser.add_argument("--all", action="store_true", help="Run all scheduled flows sequentially")
    parser.add_argument("--run", type=str, help="Run a specific flow by name")
    args = parser.parse_args(argv)

    schedules = list_schedules()

    if args.list:
        print(f"Found {len(schedules)} schedule manifests in {SCHEDULES_DIR}:")
        for s in schedules:
            print(f"  - {s['name']:<24} [{s['cadence']:<8}] rests on: {s['rests_on']}")
        return 0

    if args.validate:
        print(f"Validating {len(schedules)} schedule manifests...")
        for s in schedules:
            print(f"  [+] {s['name']}: VALID (verb: '{s['verb']}')")
        return 0

    if args.run:
        match = [s for s in schedules if s["name"].lower() == args.run.lower()]
        if not match:
            print(f"Error: Job '{args.run}' not found.", file=sys.stderr)
            return 1
        res = execute_job(match[0])
        return 0 if res["status"] == "SUCCESS" else 1

    if args.all or len(sys.argv) == 1:
        failed = 0
        for s in schedules:
            res = execute_job(s)
            if res["status"] != "SUCCESS":
                failed += 1
        return 1 if failed > 0 else 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
