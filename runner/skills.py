"""On-disk skills: ``<ws>/skills/*/SKILL.md``.

``AGENTS_SKILLS_DIR`` (test/debug override on the CLI-selected workspace)
replaces the default directory. ``AGENTS_SKILLS_EXTRA`` is an
``os.pathsep``-separated list of additional directories; later dirs win
on name. Bodies are returned by ``skill.load``. They are not job-kernel terms.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from agents_workspace.fileoverlay import effective_entries

if TYPE_CHECKING:
    from agents_workspace import Workspace


def skill_dirs(workspace: "Workspace | None" = None) -> list[Path]:
    override = bool(os.environ.get("AGENTS_SKILLS_DIR", "").strip())
    if workspace is not None:
        ws = workspace
        primary = workspace.skills
    else:
        raw = os.environ.get("AGENTS_SKILLS_DIR", "").strip()
        if raw:
            primary = Path(raw).expanduser()
            ws = None
        else:
            from agents_workspace import Workspace

            ws = Workspace.from_env()
            primary = ws.skills
    dirs: list[Path] = []
    if ws is not None and not override:
        # Solo workspaces layer the user-plane skills BEFORE the workspace
        # skills so a workspace skill overrides a user skill on name
        # collision. Shared workspaces never see user skills.
        shared = bool(
            callable(getattr(ws, "is_shared", None)) and ws.is_shared()
        )
        if not shared:
            user_skills = _user_plane_skills(ws)
            if user_skills is not None and user_skills.is_dir():
                dirs.append(user_skills)
    dirs.append(primary)
    extra = os.environ.get("AGENTS_SKILLS_EXTRA", "").strip()
    if extra:
        for part in extra.split(os.pathsep):
            part = part.strip()
            if part:
                dirs.append(Path(part).expanduser())
    return dirs


def _user_plane_skills(ws) -> "Path | None":
    """Initialized user-plane skills dir for a solo workspace, or None."""
    try:
        raw_dir = os.environ.get("AGENTS_USER_DIR", "").strip()
        if raw_dir:
            udir = Path(raw_dir).expanduser()
            if (udir / "user.json").is_file():
                return udir / "skills"
            return None
        host = getattr(ws, "host", None)
        if host is None or not callable(getattr(host, "owner_user_id", None)):
            return None
        raw_user = os.environ.get("AGENTS_USER", "").strip()
        if raw_user and callable(getattr(host, "resolve_user", None)):
            try:
                return host.resolve_user(raw_user, create=False).skills
            except Exception:
                return None
        uid = host.owner_user_id(create=False)
        if uid and host.user_exists(uid):
            return host.user(uid).skills
    except Exception:
        return None
    return None


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[3:end].splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().lower()
        val = val.strip().strip('"').strip("'")
        if key:
            meta[key] = val
    return meta, text[end + 4 :]


def _read_skill(path: Path) -> dict[str, Any] | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    meta, _body = _parse_frontmatter(text)
    name = meta.get("name") or path.parent.name
    return {
        "name": name,
        "description": meta.get("description") or "",
        "path": str(path),
        "body": text,
    }


_SKILLS_CACHE: dict[tuple[str, ...], tuple[tuple[tuple[str, int, str, str], ...], list[dict[str, Any]]]] = {}


def list_skills(workspace: "Workspace | None" = None) -> list[dict[str, Any]]:
    """Name, description, and path. Later directories override earlier names."""
    folders = tuple(skill_dirs(workspace))
    dir_key = tuple(str(f) for f in folders)
    # Build lightweight mtime fingerprint across discovered SKILL.md files so
    # repeated calls within a warm process skip re-reading every file on disk.
    entries: list[tuple[Path, int, str, str]] = []
    for folder in folders:
        if not folder.is_dir():
            continue
        # Source files and klanker's generated sync overlay form one union.
        # Overlay entries keep domain-relative names (``<skill>/SKILL.md``);
        # the reserved projection prefix never becomes a skill name.
        for rel, effective in effective_entries(folder).items():
            parts = PurePosixPath(rel).parts
            if len(parts) != 2 or parts[1] != "SKILL.md":
                continue
            path = effective.path
            try:
                mtime = path.stat().st_mtime_ns
            except OSError:
                continue
            # Generated files only have millisecond mtimes, while HLC ords
            # distinguish same-millisecond versions. Include the manifest ord
            # and origin in the fingerprint or a fast successive sync can be
            # invisible to a warm in-process cache.
            entries.append((path, mtime, effective.ord, effective.origin))
    sig = tuple((str(p), m, o, origin) for p, m, o, origin in entries)
    cached = _SKILLS_CACHE.get(dir_key)
    if cached is not None and cached[0] == sig:
        return [dict(r) for r in cached[1]]

    found: dict[str, dict[str, Any]] = {}
    for path, _mtime, _ord, _origin in entries:
        row = _read_skill(path)
        if row is None:
            continue
        found[str(row["name"])] = row
    result = [found[key] for key in sorted(found)]
    _SKILLS_CACHE[dir_key] = (sig, [dict(r) for r in result])
    return result


def load_skill(name: str, workspace: "Workspace | None" = None) -> str | None:
    """Full SKILL.md text, or None when the name is unknown."""
    needle = (name or "").strip().lower()
    if not needle:
        return None
    for row in list_skills(workspace):
        if str(row["name"]).lower() == needle:
            return str(row["body"])
    return None


def skills_prompt_block(workspace: "Workspace | None" = None) -> str:
    rows = list_skills(workspace)
    if not rows:
        return ""
    lines = ["Skills (call skill.load with the name to read the full SKILL.md):"]
    for row in rows:
        desc = str(row.get("description") or "").strip()
        if desc:
            lines.append(f"- {row['name']}: {desc}")
        else:
            lines.append(f"- {row['name']}")
    return "\n".join(lines)


def format_skill_list(
    rows: list[dict[str, Any]] | None = None,
    workspace: "Workspace | None" = None,
) -> str:
    items = list_skills(workspace) if rows is None else rows
    if not items:
        return "(no skills)"
    lines = []
    for row in items:
        desc = str(row.get("description") or "").replace("\n", " ").strip()
        lines.append(f"{row['name']}\t{desc}".rstrip())
    return "\n".join(lines)
