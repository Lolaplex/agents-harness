"""Workspace-owned artifact store and CLI artifact envelope extraction.

Artifacts are copied into the active workspace before they are referenced.
A tool claim is only a claim: paths resolve strictly, denied workspace/host
control-plane paths fail closed, symlink escapes fail closed, byte types are
sniffed for executable-image/PDF confusion, and the index is replaced
atomically.
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import secrets
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

ARTIFACT_MARKER = "__AGENTS_ARTIFACT__ "
ARTIFACT_ID_RE = re.compile(r"^art_[0-9a-f]{16}$")
ARTIFACT_INDEX_VERSION = 1
DEFAULT_ARTIFACT_MAX_BYTES = 25 * 1024 * 1024

_SAFE_EXT_RE = re.compile(r"^\.[A-Za-z0-9]{1,10}$")
_INDEX_LOCK = threading.RLock()
_CONTEXT = threading.local()

_MAGIC_MIMES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"%PDF-", "application/pdf"),
)
_PROTECTED_MIMES = {
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "application/pdf",
}
_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "application/pdf": ".pdf",
    "image/svg+xml": ".svg",
    "text/plain": ".txt",
    "application/json": ".json",
}


class ArtifactError(ValueError):
    """A refused artifact claim or a failed artifact-store write."""


def artifact_max_bytes() -> int:
    raw = os.environ.get("AGENTS_ARTIFACT_MAX_BYTES", "").strip()
    if not raw:
        return DEFAULT_ARTIFACT_MAX_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_ARTIFACT_MAX_BYTES


def _path_key(path: Path) -> str:
    try:
        text = os.path.normcase(os.path.normpath(str(path.expanduser().resolve(strict=False))))
    except (OSError, RuntimeError):
        text = os.path.normcase(os.path.normpath(str(path.expanduser().absolute())))
    for prefix in ("\\\\?\\unc\\", "\\\\?\\"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text


def _lexical_key(path: Path) -> str:
    text = os.path.normcase(os.path.normpath(str(path.expanduser().absolute())))
    for prefix in ("\\\\?\\unc\\", "\\\\?\\"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text


def _under_lexical(root: Path, path: Path) -> bool:
    root_s = _lexical_key(root)
    child_s = _lexical_key(path)
    if not root_s or not child_s:
        return False
    if child_s == root_s:
        return True
    prefix = root_s if root_s.endswith(os.sep) else root_s + os.sep
    return child_s.startswith(prefix)


def _under(root: Path, path: Path) -> bool:
    root_s = _path_key(root)
    child_s = _path_key(path)
    if not root_s or not child_s:
        return False
    if child_s == root_s:
        return True
    prefix = root_s if root_s.endswith(os.sep) else root_s + os.sep
    return child_s.startswith(prefix)


def _lexical_absolute(raw: str | Path) -> Path:
    candidate = Path(str(raw)).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return Path(os.path.normpath(str(candidate)))


def _resolved_existing(raw: str | Path) -> Path:
    try:
        return Path(str(raw)).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ArtifactError("path does not exist or cannot be resolved") from exc


def _denied_paths(ws: Any) -> list[Path]:
    try:
        from agents_workspace import denied_paths

        return list(denied_paths(ws))
    except Exception:
        return []


def _critical_system_root(path: Path) -> bool:
    key = _path_key(path)
    if not key:
        return True
    parts = [part.strip("\\/").lower() for part in path.parts if part.strip("\\/")]
    if parts and re.match(r"^[a-z]:$", parts[0]):
        parts = parts[1:]
    if not parts and (key.startswith(("\\\\", "/")) or ":" in key):
        return True
    try:
        if _path_key(Path.home()) == key:
            return True
    except Exception:
        pass
    critical = {"etc", "windows", "program files", "program files (x86)"}
    return bool(parts and parts[0] in critical)


def _workdir_allowed(ws: Any, workdir: Path) -> bool:
    """External workdirs count only when they are explicit and non-sensitive."""
    if _under(ws.dir, workdir):
        return True
    # A configured workdir under host control-plane infrastructure is never an
    # artifact source. This also excludes host run/, secrets/, keys/, logs/,
    # clients/, providers/, and other workspaces under <host>/workspaces.
    host_dir = getattr(getattr(ws, "host", None), "dir", None)
    if host_dir is not None and _under(Path(host_dir), workdir):
        return False
    if _critical_system_root(workdir):
        return False
    for denied in _denied_paths(ws):
        if _under(denied, workdir) or _under(workdir, denied):
            return False
    return True


def _artifact_allowed_root_pairs(ws: Any) -> list[tuple[Path, Path]]:
    """(raw, resolved) source roots permitted for file-artifact claims."""
    base = Path(ws.dir)
    roots = [
        base / "browser",
        base / "artifacts",
        base / "content",
        base / "work",
        base / "tmp",
    ]
    raw_workdir = Path(ws.workdir).expanduser()
    try:
        workdir = raw_workdir.resolve(strict=False)
    except (OSError, RuntimeError):
        workdir = raw_workdir.absolute()
    if _workdir_allowed(ws, workdir):
        roots.append(raw_workdir)
    out: list[tuple[Path, Path]] = []
    keys: set[str] = set()
    for root in roots:
        raw = Path(root).expanduser()
        try:
            resolved = raw.resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = raw.absolute()
        key = _path_key(resolved)
        if key and key not in keys:
            keys.add(key)
            out.append((raw, resolved))
    return out


def artifact_allowed_roots(ws: Any) -> list[Path]:
    """Resolved source roots permitted for file-artifact claims."""
    return [resolved for _raw, resolved in _artifact_allowed_root_pairs(ws)]


def _validate_source_path(path: str | Path, ws: Any) -> tuple[Path, Path]:
    lexical = _lexical_absolute(path)
    if not lexical.exists():
        raise ArtifactError("path does not exist")
    try:
        if not lexical.is_file():
            raise ArtifactError("path is not a regular file")
    except OSError as exc:
        raise ArtifactError("path is not a regular file") from exc
    resolved = _resolved_existing(lexical)

    denied = _denied_paths(ws)
    for denied_root in denied:
        if _under_lexical(denied_root, lexical) or _under(denied_root, resolved):
            raise ArtifactError("path is in a denied workspace or host location")

    root_pairs = _artifact_allowed_root_pairs(ws)
    lexical_roots = [
        resolved_root
        for raw_root, resolved_root in root_pairs
        if _under_lexical(raw_root, lexical) or _under_lexical(resolved_root, lexical)
    ]
    resolved_roots = [
        resolved_root
        for _raw_root, resolved_root in root_pairs
        if _under(resolved_root, resolved)
    ]
    ws_dir = Path(ws.dir)
    try:
        ws_dir_resolved = ws_dir.expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        ws_dir_resolved = ws_dir.expanduser().absolute()
    lexical_in_ws = _under_lexical(ws_dir, lexical) or _under_lexical(ws_dir_resolved, lexical)
    resolved_in_ws = _under(ws_dir, resolved)

    if not lexical_roots:
        raise ArtifactError("path is outside allowed artifact roots")
    if not resolved_roots:
        if lexical_in_ws and not resolved_in_ws:
            raise ArtifactError("symlink escape outside workspace")
        raise ArtifactError("symlink escape outside artifact root")

    # A symlink may never change the root class. In particular a workspace-local
    # link whose target escapes <ws.dir> fails closed even when the target is a
    # separately configured workdir.
    if lexical_roots[0] != resolved_roots[0]:
        raise ArtifactError("symlink escape outside artifact root")
    if lexical_in_ws and not resolved_in_ws:
        raise ArtifactError("symlink escape outside workspace")
    return lexical, resolved


@contextmanager
def _locked_artifact_index(ws: Any) -> Iterator[None]:
    """Cooperative cross-process index lock, plus the in-process mutex."""
    with _INDEX_LOCK:
        store = artifact_store_dir(ws)
        store.mkdir(parents=True, exist_ok=True)
        lock_path = store / "index.lock"
        fh = open(lock_path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            fh.close()


def artifact_store_dir(ws: Any) -> Path:
    return Path(ws.dir) / "artifacts"


def artifact_files_dir(ws: Any) -> Path:
    return artifact_store_dir(ws) / "files"


def artifact_index_path(ws: Any) -> Path:
    return artifact_store_dir(ws) / "index.json"


def _empty_index() -> dict[str, Any]:
    return {"version": ARTIFACT_INDEX_VERSION, "artifacts": {}}


def _read_index(ws: Any) -> dict[str, Any]:
    path = artifact_index_path(ws)
    if not path.exists():
        return _empty_index()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError("artifact index is corrupt") from exc
    if not isinstance(data, dict) or data.get("version") != ARTIFACT_INDEX_VERSION:
        raise ArtifactError("artifact index has an unsupported shape")
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ArtifactError("artifact index has an unsupported shape")
    return {"version": ARTIFACT_INDEX_VERSION, "artifacts": artifacts}


def _write_index(ws: Any, data: dict[str, Any]) -> None:
    store = artifact_store_dir(ws)
    store.mkdir(parents=True, exist_ok=True)
    path = artifact_index_path(ws)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise ArtifactError("artifact index write failed") from exc


def _sniff_mime(data: bytes) -> str:
    for magic, mime in _MAGIC_MIMES:
        if data.startswith(magic):
            return mime
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


def _clean_mime(value: Any) -> str:
    text = str(value or "").split(";", 1)[0].strip().lower()
    if not re.match(r"^[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*$", text):
        return ""
    return text


def normalize_mime(data: bytes, *, name: str = "", mime: str = "") -> str:
    """Normalize a byte type; spoofed protected extensions never become real."""
    magic = _sniff_mime(data)
    if magic:
        return magic
    guessed = ""
    if name:
        guessed = _clean_mime(mimetypes.guess_type(name)[0] or "")
    supplied = _clean_mime(mime)
    candidate = guessed or supplied or "application/octet-stream"
    if candidate in _PROTECTED_MIMES:
        return "application/octet-stream"
    return candidate


def artifact_kind(mime: str) -> str:
    normalized = _clean_mime(mime)
    if normalized in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        return "image"
    if normalized.startswith("video/"):
        return "video"
    if normalized.startswith("audio/"):
        return "audio"
    if normalized == "application/pdf":
        return "pdf"
    return "file"


def _safe_name(value: Any, fallback: str = "artifact") -> str:
    text = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
    text = re.sub(r"[\x00-\x1f\x7f]", "", text).strip()
    return (text or fallback)[:160]


def _safe_ext(name: str, mime: str, source: Path | None = None) -> str:
    if mime in _MIME_EXT:
        return _MIME_EXT[mime]
    suffix = Path(name).suffix.lower() if name else ""
    if not suffix and source is not None:
        suffix = source.suffix.lower()
    if _SAFE_EXT_RE.match(suffix):
        return suffix
    return ".bin"


def _new_artifact_id(existing: dict[str, Any], files_dir: Path) -> str:
    for _ in range(100):
        artifact_id = "art_" + secrets.token_hex(8)
        if artifact_id in existing:
            continue
        if not list(files_dir.glob(artifact_id + ".*")):
            return artifact_id
    raise ArtifactError("could not allocate artifact id")


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise ArtifactError("artifact byte write failed") from exc


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _artifact_ref(
    ws: Any,
    artifact_id: str,
    stored: Path,
    *,
    name: str,
    mime: str,
    size: int,
    sha256: str,
    module: str = "",
    tool: str = "",
    session: str = "",
    run: str = "",
) -> dict[str, Any]:
    try:
        rel = stored.relative_to(Path(ws.dir)).as_posix()
    except ValueError:
        raise ArtifactError("stored artifact escaped the workspace")
    return {
        "id": artifact_id,
        "rel_path": rel,
        "name": name,
        "mime": mime,
        "kind": artifact_kind(mime),
        "size": size,
        "sha256": sha256,
        "module": str(module or ""),
        "tool": str(tool or ""),
        "session": str(session or ""),
        "run": str(run or ""),
        "created_at": _utc_now(),
    }


def _store_bytes(
    data: bytes,
    *,
    ws: Any,
    name: str = "",
    mime: str = "",
    module: str = "",
    tool: str = "",
    session: str = "",
    run: str = "",
    source: Path | None = None,
) -> dict[str, Any]:
    cap = artifact_max_bytes()
    if len(data) > cap:
        raise ArtifactError(f"artifact exceeds size cap ({cap} bytes)")
    clean_name = _safe_name(name or (source.name if source is not None else "artifact"))
    normalized = normalize_mime(data, name=clean_name, mime=mime)
    artifact_files = artifact_files_dir(ws)
    artifact_files.mkdir(parents=True, exist_ok=True)
    with _locked_artifact_index(ws):
        index = _read_index(ws)
        artifacts = index["artifacts"]
        artifact_id = _new_artifact_id(artifacts, artifact_files)
        ext = _safe_ext(clean_name, normalized, source)
        stored = artifact_files / f"{artifact_id}{ext}"
        digest = hashlib.sha256(data).hexdigest()
        ref = _artifact_ref(
            ws,
            artifact_id,
            stored,
            name=clean_name,
            mime=normalized,
            size=len(data),
            sha256=digest,
            module=module,
            tool=tool,
            session=session,
            run=run,
        )
        _write_bytes(stored, data)
        artifacts[artifact_id] = ref
        _write_index(ws, index)
        return dict(ref)


def store_upload(
    chunks: Iterable[bytes],
    *,
    ws: Any,
    name: str = "",
    mime: str = "",
    session: str = "",
) -> dict[str, Any]:
    """Store a file a person sent, in pieces, and index it as an upload.

    The size cap guards against files a tool claims; a person's own file has
    none, so the bytes never sit in memory as a whole. If ``chunks`` raises,
    nothing is kept.
    """
    clean_name = _safe_name(name, "file")
    files_dir = artifact_files_dir(ws)
    files_dir.mkdir(parents=True, exist_ok=True)
    tmp = files_dir / f".upload-{os.getpid()}-{secrets.token_hex(8)}.tmp"
    digest = hashlib.sha256()
    head = b""
    size = 0
    try:
        with open(tmp, "xb") as fh:
            for chunk in chunks:
                if len(head) < 16:
                    head += chunk[:16]
                digest.update(chunk)
                size += len(chunk)
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        if not size:
            raise ArtifactError("file is empty")
        normalized = normalize_mime(head, name=clean_name, mime=mime)
        with _locked_artifact_index(ws):
            index = _read_index(ws)
            artifact_id = _new_artifact_id(index["artifacts"], files_dir)
            stored = files_dir / f"{artifact_id}{_safe_ext(clean_name, normalized)}"
            ref = _artifact_ref(
                ws,
                artifact_id,
                stored,
                name=clean_name,
                mime=normalized,
                size=size,
                sha256=digest.hexdigest(),
                module="upload",
                session=session,
            )
            os.replace(tmp, stored)
            index["artifacts"][artifact_id] = ref
            _write_index(ws, index)
            return dict(ref)
    finally:
        tmp.unlink(missing_ok=True)


def register_artifact_bytes(
    data: bytes | bytearray | memoryview | str,
    *,
    ws: Any,
    name: str = "",
    mime: str = "",
    module: str = "",
    tool: str = "",
    session: str = "",
    run: str = "",
    base64_encoded: bool | None = None,
) -> dict[str, Any]:
    """Register artifact bytes (base64 text for MCP blocks) in ``ws``."""
    if isinstance(data, str):
        encoded = True if base64_encoded is None else base64_encoded
        if encoded:
            try:
                raw = base64.b64decode(data, validate=True)
            except Exception as exc:
                raise ArtifactError("invalid base64 artifact data") from exc
        else:
            raw = data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        raise ArtifactError("artifact data must be bytes or base64 text")
    return _store_bytes(
        raw,
        ws=ws,
        name=name,
        mime=mime,
        module=module,
        tool=tool,
        session=session,
        run=run,
    )


def register_artifact_file(
    path: str | Path,
    *,
    ws: Any,
    name: str = "",
    mime: str = "",
    module: str = "",
    tool: str = "",
    session: str = "",
    run: str = "",
) -> dict[str, Any]:
    """Validate a tool-claimed file, copy it into ``<ws>/artifacts``, and index it."""
    lexical, resolved = _validate_source_path(path, ws)
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        raise ArtifactError("path is not a regular file") from exc
    cap = artifact_max_bytes()
    if size > cap:
        raise ArtifactError(f"artifact exceeds size cap ({cap} bytes)")
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        raise ArtifactError("artifact file cannot be read") from exc
    if len(data) > cap:
        raise ArtifactError(f"artifact exceeds size cap ({cap} bytes)")
    return _store_bytes(
        data,
        ws=ws,
        name=name or lexical.name,
        mime=mime,
        module=module,
        tool=tool,
        session=session,
        run=run,
        source=lexical,
    )


def artifact_line(ref: dict[str, Any]) -> str:
    return (
        f"[artifact: {ref.get('id', '')} {ref.get('name', '')} "
        f"({ref.get('mime', '')}, {ref.get('size', 0)} bytes)]"
    )


def extract_cli_artifacts(
    text: str,
    *,
    ws: Any,
    module: str,
    tool: str,
    session: str,
    run: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract ``__AGENTS_ARTIFACT__ `` stdout envelope lines.

    Valid claims are copied into the workspace store and replaced by concise
    references. Hostile or malformed claims are replaced by loud rejection
    notices and are never registered.
    """
    if not text:
        return text or "", []
    out: list[str] = []
    refs: list[dict[str, Any]] = []
    for line in str(text).splitlines(keepends=True):
        ending = "\n" if line.endswith("\n") else ""
        body = line[:-1] if ending else line
        if not body.startswith(ARTIFACT_MARKER):
            out.append(line)
            continue
        payload_text = body[len(ARTIFACT_MARKER):].strip()
        try:
            payload = json.loads(payload_text)
            if not isinstance(payload, dict):
                raise ValueError("envelope is not an object")
            claimed_path = payload.get("path")
            if not isinstance(claimed_path, str) or not claimed_path.strip():
                raise ArtifactError("artifact envelope missing path")
            ref = register_artifact_file(
                claimed_path,
                ws=ws,
                name=str(payload.get("name") or ""),
                mime=str(payload.get("mime") or ""),
                module=module,
                tool=tool,
                session=session,
                run=run,
            )
            refs.append(ref)
            replacement = artifact_line(ref)
        except ArtifactError as exc:
            replacement = f"[artifact rejected: {exc}]"
        except (ValueError, json.JSONDecodeError):
            replacement = "[artifact rejected: invalid artifact envelope json]"
        out.append(replacement + ending)
    return "".join(out), refs


def get_artifact(ws: Any, artifact_id: str) -> dict[str, Any] | None:
    if not ARTIFACT_ID_RE.match(str(artifact_id or "")):
        return None
    try:
        ref = _read_index(ws)["artifacts"].get(artifact_id)
    except ArtifactError:
        return None
    return dict(ref) if isinstance(ref, dict) else None


def list_artifacts(
    ws: Any,
    *,
    session: str | None = None,
    run: str | None = None,
) -> list[dict[str, Any]]:
    try:
        rows = list(_read_index(ws)["artifacts"].values())
    except ArtifactError:
        return []
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if session is not None and row.get("session") != session:
            continue
        if run is not None and row.get("run") != run:
            continue
        out.append(dict(row))
    out.sort(key=lambda row: (str(row.get("created_at") or ""), str(row.get("id") or "")))
    return out


@contextmanager
def artifact_context(
    *,
    ws: Any = None,
    module: str | None = None,
    tool: str | None = None,
    session: str | None = None,
    run: str | None = None,
) -> Iterator[None]:
    """Thread-local artifact provenance for in-process MCP result conversion."""
    previous = getattr(_CONTEXT, "value", {})
    current = dict(previous)
    if ws is not None:
        current["ws"] = ws
    for key, value in (("module", module), ("tool", tool), ("session", session), ("run", run)):
        if value is not None:
            current[key] = value
    _CONTEXT.value = current
    try:
        yield
    finally:
        _CONTEXT.value = previous


def current_artifact_context() -> dict[str, Any]:
    value = getattr(_CONTEXT, "value", {})
    return dict(value) if isinstance(value, dict) else {}


def resolve_workspace(ws: Any = None) -> Any:
    if ws is not None:
        return ws
    try:
        from agents_workspace import Workspace

        return Workspace.from_env()
    except Exception as exc:
        raise ArtifactError("no active workspace for artifact registration") from exc
