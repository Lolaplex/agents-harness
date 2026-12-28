"""External MCP client bridge.

Config file ``~/.agents/mcp.json`` (override ``AGENTS_MCP_CONFIG``), Claude/Cursor
shape::

    {"mcpServers": {"name": {"command": "...", "args": [], "env": {}}
                             | {"url": "https://...", "headers": {}}},
     "allow": {"name": ["tool*"]},
     "deny": {"name": ["secret*"]}}

``${ENV_VAR}`` is expanded in commands, args, env values, urls, and headers.
OAuth is out of scope.

Session strategy: each ``runner.loop`` turn is a new process, so there is no
cross-turn MCP session. Tool *schemas* are cached in memory and in
``<host>/cache/mcp-tools-cache.json`` (TTL ``AGENTS_MCP_CACHE_SEC``, default 300s;
``0`` refreshes every list). Each ``call_job`` opens a short-lived session,
initializes, calls one tool, and closes it. Stdio and streamable HTTP are
served by the stdlib wire client below — no SDK needed. SSE (legacy
transport, ``transport`` = ``sse`` or a ``/sse`` URL) still uses the optional
``agents-harness[mcp]`` SDK extra when installed and fails loud otherwise.
The executor stays stdlib.

Catalog names are ``mcp.<server>.<tool>`` with kind ``mcp_remote``. Side
effects follow ``side_effects``, then ``mutates``, then ``readOnlyHint``.
A missing class means the tool mutates (approval gate). Hand-written modules
of the same name win.

MCP initialize ``instructions`` are captured as capability metadata, bounded at
4000 characters. They are promoted only for servers loaded from trusted host
config layers, an explicit config path, or a workspace-overlay server that
survived the existing host-controlled stdio/url permission gate. Trust
provenance is out-of-band object metadata rather than a JSON/config key, raw
caller-supplied config dicts do not promote them, module JSON cannot self-claim
instruction trust, approval/env admission state is part of cache keys, and the
prompt renderer dedupes/caps the resulting block outside the fast tier.
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .artifacts import (
    ArtifactError,
    artifact_line,
    current_artifact_context,
    register_artifact_bytes,
    resolve_workspace,
)
from .workspace_config import resolve_workspace_no_create

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE = re.compile(r"[^A-Za-z0-9_-]")
_WS_ID_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_CACHE_MEM: dict[str, Any] = {"key": None, "modules": []}
MCP_CACHE_VERSION = 2
_MAX_INSTRUCTION_CHARS = 4000
_INSTRUCTION_CLIP_MARKER = "\n[server instructions clipped]"
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_instructions(value: Any) -> str:
    """Normalize a server-declared instruction string and bound its size."""
    if not isinstance(value, str):
        return ""
    text = _CONTROL_CHARS.sub("", value.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if len(text) > _MAX_INSTRUCTION_CHARS:
        budget = max(0, _MAX_INSTRUCTION_CHARS - len(_INSTRUCTION_CLIP_MARKER))
        text = text[:budget].rstrip() + _INSTRUCTION_CLIP_MARKER
    return text


def _host_dir() -> Path:
    try:
        from agents_workspace import Host

        return Host.from_env().dir
    except ImportError:
        raw = os.environ.get("AGENTS_HOST_DIR", "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
        return (Path.home() / ".agents").resolve()


def mcp_config_path() -> Path:
    """Host ``mcp.json``. ``AGENTS_MCP_CONFIG_FILE`` wins (alias
    ``AGENTS_MCP_CONFIG``, one release)."""
    raw = os.environ.get("AGENTS_MCP_CONFIG_FILE", "").strip()
    if not raw:
        raw = os.environ.get("AGENTS_MCP_CONFIG", "").strip()
        if raw:
            import warnings

            warnings.warn(
                "AGENTS_MCP_CONFIG is deprecated; use AGENTS_MCP_CONFIG_FILE "
                "(alias removed after one release)",
                DeprecationWarning,
                stacklevel=2,
            )
    if raw:
        return Path(raw).expanduser()
    try:
        from agents_workspace import Host

        return Host.from_env().mcp_json
    except ImportError:
        return _host_dir() / "mcp.json"


def mcp_cache_path() -> Path:
    """``<host>/cache/mcp-tools-cache.json``. ``AGENTS_MCP_CACHE_FILE`` wins
    (alias ``AGENTS_MCP_CACHE``, one release)."""
    raw = os.environ.get("AGENTS_MCP_CACHE_FILE", "").strip()
    if not raw:
        raw = os.environ.get("AGENTS_MCP_CACHE", "").strip()
        if raw:
            import warnings

            warnings.warn(
                "AGENTS_MCP_CACHE is deprecated; use AGENTS_MCP_CACHE_FILE "
                "(alias removed after one release)",
                DeprecationWarning,
                stacklevel=2,
            )
    if raw:
        return Path(raw).expanduser()
    try:
        from agents_workspace import Host

        host = Host.from_env()
    except ImportError:
        return _host_dir() / "cache" / "mcp-tools-cache.json"
    try:
        ws = _resolve_ws_no_create()
    except Exception:
        ws = None
    if ws is not None:
        return host.cache / f"mcp-tools-cache-{ws.id}.json"
    return host.cache / "mcp-tools-cache.json"


def _cache_ttl() -> float:
    raw = os.environ.get("AGENTS_MCP_CACHE_SEC", "").strip()
    if not raw:
        return 300.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 300.0


def _connect_timeout() -> float:
    raw = os.environ.get("AGENTS_MCP_CONNECT_TIMEOUT", "").strip()
    if not raw:
        return 10.0
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 10.0


def interpolate(value: str) -> str:
    return _ENV.sub(lambda match: os.environ.get(match.group(1), ""), value)


def _interpolate(value: Any) -> Any:
    if isinstance(value, str):
        return interpolate(value)
    if isinstance(value, list):
        return [_interpolate(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _interpolate(item) for key, item in value.items()}
    return value


def _load_one(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[!] MCP config {path}: {exc}", file=sys.stderr)
        return None
    return data if isinstance(data, dict) else None


def _merge_mcp(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Workspace overlay wins per key; dict sections merge deep."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def _resolve_ws_no_create():
    """Resolve the active Workspace without creating a missing workspace dir."""
    from agents_workspace import Host, Workspace

    host = Host.from_env()
    if os.environ.get("AGENTS_WORKSPACE_ROOT", "").strip() or host.has_legacy_layout():
        try:
            return Workspace.from_env()
        except ValueError:
            return None
    return resolve_workspace_no_create(host)


def _workspace_overlay_targets() -> tuple[str, Path | None]:
    """Resolve ``(ws_id, <ws>/mcp.json)`` without creating a default workspace."""
    try:
        from agents_workspace import Host, Workspace  # noqa: F401
    except ImportError:
        ws_id = os.environ.get("AGENTS_WORKSPACE", "").strip()
        if not (_WS_ID_OK.match(ws_id) and ".." not in ws_id):
            return "", None
        return ws_id, _host_dir() / "workspaces" / ws_id / "mcp.json"

    ws = _resolve_ws_no_create()
    if ws is not None:
        return ws.id, ws.mcp_json
    env_ws = os.environ.get("AGENTS_WORKSPACE", "").strip()
    if env_ws and _WS_ID_OK.match(env_ws) and ".." not in env_ws:
        return env_ws, None
    return "", None


def _expand_trusted(data: dict[str, Any]) -> dict[str, Any]:
    """Expand ``${VAR}`` via host/workspace secret vault when available, else env."""
    try:
        from agents_workspace import Host, expand_secrets
    except ImportError:
        return _interpolate(data)
    env: dict[str, str] | None = None
    if not str(os.environ.get("AGENTS_KEYRING") or "").strip():
        try:
            Path.home()
        except RuntimeError:
            # secrets._keyring_enabled checks default_host_dir() -> Path.home()
            # when AGENTS_KEYRING is unset; disable keyring in homedir-less envs.
            env = {**os.environ, "AGENTS_KEYRING": "0"}
    return expand_secrets(
        data,
        ws=_resolve_ws_no_create(),
        host=Host.from_env(),
        env=env,
        trusted=True,
    )


def _config_layers() -> tuple[Path, Path | None, Path | None]:
    """Return ``(host_cfg, host_ws_overlay, ws_overlay)`` paths."""
    cfg_path = mcp_config_path()
    host_dir = _host_dir()
    ws_id, ws_mcp = _workspace_overlay_targets()
    host_ws_path = (host_dir / "mcp" / f"ws-{ws_id}.json") if ws_id else None
    return cfg_path, host_ws_path, ws_mcp


class _McpConfig(dict):
    """Config document plus out-of-band instruction-trust provenance."""

    def __init__(self, data: dict[str, Any], trusted_instruction_servers: set[str]):
        super().__init__(data)
        self._instructions_trusted_servers = frozenset(trusted_instruction_servers)


def _with_instruction_trust(cfg: dict[str, Any], names: set[str]) -> dict[str, Any]:
    """Attach server names whose initialize instructions may enter prompts.

    Trust provenance deliberately lives on the Python config object, not in the
    JSON-like server spec: raw dicts and config files cannot self-claim it with
    an in-band ``_instructions_trusted`` key.
    """
    return _McpConfig(cfg, names)


def _trusted_instruction_servers(cfg: dict[str, Any]) -> frozenset[str]:
    names = getattr(cfg, "_instructions_trusted_servers", frozenset())
    if isinstance(names, frozenset):
        return names
    return frozenset()


def load_mcp_config(path: Path | None = None) -> dict[str, Any] | None:
    """Host ``mcp.json``, optional host ``<host>/mcp/ws-<id>.json`` (both
    vault/env-expanded), plus unexpanded ``<ws>/mcp.json``.

    An explicit ``path`` short-circuits the merge.
    """
    if path is not None:
        data = _load_one(path)
        if data is None:
            return None
        expanded = _expand_trusted(data)
        return _with_instruction_trust(expanded, set(server_map(expanded)))
    cfg_path, host_ws_path, ws_mcp = _config_layers()
    data: dict[str, Any] = {}
    found = False
    raw_host = _load_one(cfg_path)
    if raw_host is not None:
        data = _expand_trusted(raw_host)
        found = True
    if host_ws_path is not None and host_ws_path != cfg_path and host_ws_path.is_file():
        raw_host_ws = _load_one(host_ws_path)
        if raw_host_ws is not None:
            data = _merge_mcp(data, _expand_trusted(raw_host_ws))
            found = True
    trusted_names = set(server_map(data))
    ws_trusted_names: set[str] = set()
    if (
        ws_mcp is not None
        and ws_mcp != cfg_path
        and ws_mcp != host_ws_path
        and ws_mcp.is_file()
    ):
        raw_ws = _load_one(ws_mcp)
        if raw_ws is not None:
            # Agent-writable <ws>/mcp.json must never expand ${ENV} or vault
            # secrets, and stdio servers need an approval-policy allow.
            raw_ws = _strip_untrusted_stdio(raw_ws, data)
            ws_trusted_names = set(server_map(raw_ws))
            data = _merge_ws_overlay(data, raw_ws)
            found = True
    if not found or not data:
        return None
    return _with_instruction_trust(data, trusted_names | ws_trusted_names)


def server_map(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for section in ("servers", "mcpServers"):
        raw = cfg.get(section)
        if not isinstance(raw, dict):
            continue
        for name, spec in raw.items():
            if isinstance(spec, dict):
                out[str(name)] = spec
    return out


def _ws_rule_permitted(action: str, server: str) -> bool:
    """An approval rule ``allow`` on ``<action>:<server>`` (or ``*``)
    explicitly permits a ws-overlay server of that kind. ``deny``/``ask``
    and silence refuse it. Only host-trusted layers count — a rule inside
    the agent-writable ``<ws>/config.json`` can never permit it."""
    try:
        from .approval_policy import load_trusted_rules, rule_matches
    except ImportError:
        return False
    try:
        rules = load_trusted_rules()
    except Exception:
        return False
    allowed = False
    for rule in rules:
        if not rule_matches(rule.action, f"{action}:{server}"):
            continue
        if rule.decision != "allow":
            return False
        allowed = True
    return allowed


def _ws_stdio_permitted(server: str) -> bool:
    return _ws_rule_permitted("mcp.stdio", server)


def _ws_url_permitted(server: str) -> bool:
    """A ws-overlay ``url`` server needs ``AGENTS_ALLOW_WS_MCP_URL=1`` or a
    trusted approval-policy allow on ``mcp.url:<server>`` (or the stdio
    rule, which already trusts the server name). Anything less is an SSRF
    and tool-injection hole: the agent-writable file must never point the
    harness at an attacker-picked remote."""
    raw = os.environ.get("AGENTS_ALLOW_WS_MCP_URL", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    return _ws_rule_permitted("mcp.url", server) or _ws_stdio_permitted(server)


def _strip_untrusted_stdio(
    ws_doc: dict[str, Any], trusted: dict[str, Any]
) -> dict[str, Any]:
    """Drop ws-overlay servers the trusted layers never permitted.

    A ``command`` spec spawns an arbitrary host binary; the agent-writable
    ws layer may only mount one when a trusted rule allows it. A ``url``
    spec pointed solely by the ws layer is an SSRF / tool-injection hole
    and needs ``AGENTS_ALLOW_WS_MCP_URL`` or a trusted allow. Both
    ``mcpServers`` and ``servers`` sections are inspected — ``server_map``
    accepts either, so stripping only one would be a bypass. An overlay
    entry that would edit a trusted spec is refused for the same reason.
    """
    trusted_servers = server_map(trusted)
    for section in ("mcpServers", "servers"):
        if section not in ws_doc:
            continue
        servers = ws_doc.get(section)
        if not isinstance(servers, dict):
            del ws_doc[section]
            print(
                f"[!] MCP ws section '{section}' refused: server sections must be objects",
                file=sys.stderr,
            )
            continue
        for name, spec in list(servers.items()):
            if str(name) in trusted_servers:
                del servers[name]
                print(
                    f"[!] MCP ws server '{name}' refused: workspace overlay "
                    "cannot edit a trusted host server",
                    file=sys.stderr,
                )
                continue
            if not isinstance(spec, dict):
                del servers[name]
                print(
                    f"[!] MCP ws server '{name}' refused: server spec must be an object",
                    file=sys.stderr,
                )
                continue
            stdio = bool(spec.get("command"))
            if stdio and not _ws_stdio_permitted(str(name)):
                del servers[name]
                print(
                    f"[!] MCP ws server '{name}' refused: stdio needs an "
                    "approval-policy allow (mcp.stdio:<server>)",
                    file=sys.stderr,
                )
                continue
            introduces_url = bool(spec.get("url"))
            if introduces_url and not _ws_url_permitted(str(name)):
                del servers[name]
                print(
                    f"[!] MCP ws server '{name}' refused: url servers from "
                    "<ws>/mcp.json need AGENTS_ALLOW_WS_MCP_URL=1 or an "
                    "approval-policy allow (mcp.url:<server>)",
                    file=sys.stderr,
                )
    return ws_doc


def _merge_ws_overlay(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge the agent-writable ``<ws>/mcp.json`` over trusted config.

    Host ``deny`` rules are additive-only: the ws layer may add patterns
    but never clear or weaken a trusted one. Host ``allow`` keys win over
    the ws overlay, so the ws layer cannot widen a host-configured allow
    list. Servers unknown to the trusted layers still follow the overlay.
    """
    out = _merge_mcp(base, overlay)

    base_deny = base.get("deny") if isinstance(base.get("deny"), dict) else {}
    over_deny = overlay.get("deny") if isinstance(overlay.get("deny"), dict) else {}
    if base_deny or over_deny:
        merged_deny: dict[str, Any] = {}
        for key in set(base_deny) | set(over_deny):
            pats: list[Any] = []
            for source in (base_deny.get(key), over_deny.get(key)):
                if isinstance(source, list):
                    for pat in source:
                        if pat not in pats:
                            pats.append(pat)
            merged_deny[key] = pats
        out["deny"] = merged_deny

    base_allow = base.get("allow") if isinstance(base.get("allow"), dict) else {}
    over_allow = overlay.get("allow") if isinstance(overlay.get("allow"), dict) else {}
    if base_allow or over_allow:
        merged_allow: dict[str, Any] = {
            key: value for key, value in over_allow.items() if key not in base_allow
        }
        for key, value in base_allow.items():
            merged_allow[key] = value
        out["allow"] = merged_allow

    return out


def tool_allowed(server: str, tool: str, cfg: dict[str, Any]) -> bool:
    deny = cfg.get("deny") if isinstance(cfg.get("deny"), dict) else {}
    deny_pats = list(deny.get(server) or []) + list(deny.get("*") or [])
    if any(fnmatch.fnmatch(tool, str(pat)) for pat in deny_pats):
        return False
    allow = cfg.get("allow") if isinstance(cfg.get("allow"), dict) else None
    if not allow or (server not in allow and "*" not in allow):
        return True
    pats = allow.get(server, allow.get("*", []))
    if not isinstance(pats, list) or not pats:
        return False
    return any(fnmatch.fnmatch(tool, str(pat)) for pat in pats)


def _safe(part: str) -> str:
    cleaned = _SAFE.sub("_", part.strip())
    return cleaned or "tool"


def _descriptor_effects(tool: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Effective mutates flag plus the metadata fields worth keeping.

    ``side_effects`` wins over ``mutates`` over ``readOnlyHint``. A descriptor
    with none of them stays mutating, which matches a missing readOnlyHint.
    """
    from .helpjson import READ_ONLY, classify_spec

    meta: dict[str, Any] = {}
    if "side_effects" in tool:
        meta["side_effects"] = tool.get("side_effects")
    if "mutates" in tool:
        meta["mutates"] = tool.get("mutates")
    ann = tool.get("annotations")
    if isinstance(ann, dict):
        meta["annotations"] = ann
    elif "readOnlyHint" in tool:
        meta["readOnlyHint"] = tool.get("readOnlyHint")
    effects = classify_spec(meta, default=None)
    if effects is None:
        read_only = bool(tool.get("readOnlyHint"))
    else:
        read_only = effects == READ_ONLY
    return (not read_only), meta


def modules_from_descriptors(
    server: str,
    tools: list[dict[str, Any]],
    *,
    used: set[str] | None = None,
    agent_instructions: str = "",
    agent_instructions_trusted: bool = False,
) -> list[dict[str, Any]]:
    """Build catalog rows from plain tool dicts (name, description, inputSchema, side effects)."""
    names = used if used is not None else set()
    rows: list[dict[str, Any]] = []
    safe_server = _safe(server)
    instructions = _clean_instructions(agent_instructions)
    for tool in tools:
        tool_name = str(tool.get("name") or "").strip()
        if not tool_name:
            continue
        mutates, meta = _descriptor_effects(tool)
        read_only = not mutates
        schema = tool.get("inputSchema") if isinstance(tool.get("inputSchema"), dict) else {
            "type": "object",
            "properties": {},
        }
        base = f"mcp.{safe_server}.{_safe(tool_name)}"
        name = base
        n = 2
        while name in names:
            name = f"{base}_{n}"
            n += 1
        names.add(name)
        description = str(tool.get("description") or "").strip()
        rows.append(
            {
                "name": name,
                "kind": "mcp_remote",
                "when": "on_request",
                "cadence": "on_request",
                "verb": f"mcp://{server}/{tool_name}",
                "rests_on": description or f"remote MCP {server}/{tool_name}",
                "expected_exit": 0,
                "timeout_sec": 60,
                "mutates": mutates,
                "readOnlyHint": read_only,
                "parameters": schema,
                "mcp_server": server,
                "mcp_tool": tool_name,
            }
        )
        if instructions:
            rows[-1]["agent_instructions"] = instructions
            if agent_instructions_trusted:
                rows[-1]["agent_instructions_trusted"] = True
        if "side_effects" in meta:
            rows[-1]["side_effects"] = meta["side_effects"]
        if isinstance(meta.get("annotations"), dict):
            rows[-1]["annotations"] = meta["annotations"]
    return rows


def _cache_key(path: Path) -> str:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0
    return f"{path}:{mtime}"


def _read_disk_cache(path: Path, key: str) -> list[dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("key") != key:
        return None
    fetched = float(data.get("fetched_at") or 0)
    if _cache_ttl() == 0 or (time.time() - fetched) > _cache_ttl():
        return None
    modules = data.get("modules")
    if not isinstance(modules, list):
        return None
    return [row for row in modules if isinstance(row, dict)]


def _write_disk_cache(path: Path, key: str, modules: list[dict[str, Any]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"key": key, "fetched_at": time.time(), "modules": modules}
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _stale_disk_cache(path: Path, key: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict) or data.get("key") != key:
        return []
    modules = data.get("modules")
    if not isinstance(modules, list):
        return []
    return [row for row in modules if isinstance(row, dict)]



_WS_ENV_PASSTHROUGH = (
    "AGENTS_WORKSPACE",
    "AGENTS_WORKSPACE_ROOT",
    "AGENTS_HOST_DIR",
    "AGENTS_SESSION_ID",
    "AGENTS_MEMORY_DIR",
    "AGENTS_MEMORY_PATH",
    "AGENTS_TRACES_DIR",
    "AGENTS_DOCS_PATH",
    "AGENTS_BROWSER_HOME",
    "AGENTS_BROWSER_PROFILE_NAME",
    "AGENTS_WORKDIR",
    "AGENTS_WORKDIR_LOCK",
    "AGENTS_STORE_DB",
    "AGENTS_PERSONA",
    "AGENTS_RULES_DIR",
    "AGENTS_SKILLS_DIR",
    "AGENTS_CONTENT_DIR",
    "AGENTS_RELAY_DIR",
    "AGENTS_MODULES_DIR",
    "AGENTS_SCHEDULES_DIR",
    "AGENTS_ROUTINE_RUNS_DIR",
    "AGENTS_PERSONAS_DIR",
    "AGENTS_USERS_FILE",
    "AGENTS_KNOWN_DIDS_FILE",
    "AGENTS_KEYS_DIR",
)

# Keys a stdio MCP child must never inherit from the parent process unless
# the server spec explicitly configures them in its own ``env`` block.
_NEVER_FORWARD = re.compile(r"^(RELAY_|LLM_|AGENTS_SYNC_TOKEN|AGENTS_APPROVAL_TOKEN|AGENTS_ACP_API_KEY)")


def _stdio_child_env(spec: dict[str, Any]) -> dict[str, str]:
    """Environment for a spawned stdio MCP server.

    ``mcp.client.stdio`` falls back to ``get_default_environment()`` when
    ``env`` is ``None``, and that default strips every ``AGENTS_*`` scoping
    key — a server spawned during a Workspace B turn would silently hit the
    host default workspace. Start from the SDK default, re-admit the
    non-secret workspace-scoping keys present in the parent environment,
    then apply the spec's own ``env`` block. Secret keys (``INFRA_SECRET_KEYS``,
    ``LLM_SECRET_KEYS``, sync/approval/ACP tokens, ``RELAY_*``) are never
    forwarded implicitly; a spec must name them explicitly.
    """
    try:
        from mcp.client.stdio import get_default_environment

        base = dict(get_default_environment())
    except Exception:
        base = {}
        for key in (
            "PATH",
            "PATHEXT",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "HOME",
            "USERPROFILE",
            "HOMEDRIVE",
            "HOMEPATH",
            "TEMP",
            "TMP",
            "LANG",
            "LC_ALL",
            "TZ",
        ):
            if os.environ.get(key):
                base[key] = os.environ[key]
    for key in _WS_ENV_PASSTHROUGH:
        value = os.environ.get(key)
        if value and not _NEVER_FORWARD.match(key):
            base[key] = str(value)
    base.setdefault("AGENTS_TRACES_PARENT_TRACED", "1")
    spec_env = spec.get("env") if isinstance(spec.get("env"), dict) else {}
    for key, value in spec_env.items():
        base[str(key)] = str(value)
    return base


# -- stdlib wire sessions ----------------------------------------------------
#
# One short-lived session = initialize handshake, a few request/response
# pairs, close. Both wires expose the same three methods: request(),
# notify(), close(). The framing helpers come from agents_workspace.mcpserve
# (the suite's own stdlib MCP implementation) — no duplicated wire logic.

_PROTOCOL_VERSION = "2024-11-05"
_CLIENT_INFO = {"name": "agents-harness", "version": "stdlib-wire"}


def _wire_primitives():
    try:
        from agents_workspace.mcpserve import encode_message, read_message

        return encode_message, read_message
    except ImportError as exc:  # agents-workspace < 0.3 — pre-shim release
        raise RuntimeError(
            "agents_workspace.mcpserve missing; upgrade agents-workspace>=0.3.0 "
            "or install the 'agents-harness[mcp]' extra"
        ) from exc


class _WireError(RuntimeError):
    pass


class _StdioWire:
    """newline-framed JSON-RPC over a spawned server process. A daemon reader
    thread parses frames off stdout into a queue so request() can wait with a
    real timeout on every platform (select() does not work on Windows pipes)."""

    def __init__(self, spec: dict[str, Any]) -> None:
        encode_message, read_message = _wire_primitives()
        self._encode = encode_message
        self._read = read_message
        argv = [str(spec["command"])] + [str(item) for item in (spec.get("args") or [])]
        try:
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=_stdio_child_env(spec),
            )
        except OSError as exc:
            raise _WireError(f"stdio spawn failed: {exc}") from exc
        self._queue: queue.Queue[Any] = queue.Queue()
        self._ids = 0
        self._reader = threading.Thread(target=self._pump, daemon=True, name="mcp-stdio-reader")
        self._reader.start()

    def _pump(self) -> None:
        assert self._proc.stdout is not None
        while True:
            try:
                message = self._read(self._proc.stdout)
            except Exception:
                message = None
            self._queue.put(message)
            if message is None:
                return

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(self._encode(payload))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise _WireError(f"stdio write failed: {exc}") from exc

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def request(self, method: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
        self._ids += 1
        msg_id = self._ids
        self._send({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WireError(f"stdio timeout waiting for '{method}' ({timeout:.0f}s)")
            try:
                message = self._queue.get(timeout=remaining)
            except queue.Empty:
                raise _WireError(f"stdio timeout waiting for '{method}' ({timeout:.0f}s)")
            if message is None:
                rc = self._proc.poll()
                raise _WireError(f"stdio server exited (rc={rc}) during '{method}'")
            if not isinstance(message, dict) or message.get("id") != msg_id:
                continue  # server notification or stray frame — not our response
            if isinstance(message.get("error"), dict):
                err = message["error"]
                raise _WireError(f"{method} failed: {err.get('message') or err}")
            result = message.get("result")
            return result if isinstance(result, dict) else {}

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()


class _HttpWire:
    """Streamable-HTTP MCP transport over urllib: one POST per message,
    JSON or SSE-framed response bodies, Mcp-Session-Id negotiation."""

    def __init__(self, url: str, headers: dict[str, str] | None) -> None:
        self._url = url
        self._headers = dict(headers or {})
        self._session_id: str | None = None
        self._ids = 0

    def _post(self, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any] | None]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self._headers,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:200]
            except Exception:
                pass
            raise _WireError(f"HTTP {exc.code} from MCP server: {detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise _WireError(f"MCP server unreachable: {exc.reason}") from exc
        with resp:
            session_header = resp.headers.get("Mcp-Session-Id")
            if session_header:
                self._session_id = session_header
            status = getattr(resp, "status", 200)
            if status == 202:
                return status, None
            raw = resp.read()
        ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype == "text/event-stream":
            return status, self._parse_sse(raw)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _WireError(f"undecodable MCP HTTP response ({ctype or 'no content-type'})") from exc
        return status, parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _parse_sse(raw: bytes) -> dict[str, Any] | None:
        """First complete JSON-RPC message out of an SSE body (data: lines,
        blank-line event separators, multi-line data concatenation)."""
        data_lines: list[str] = []
        for line in raw.decode("utf-8", "replace").splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
                continue
            if not line.strip() and data_lines:
                try:
                    parsed = json.loads("".join(data_lines))
                except json.JSONDecodeError:
                    data_lines = []
                    continue
                if isinstance(parsed, dict):
                    return parsed
                data_lines = []
        if data_lines:
            try:
                parsed = json.loads("".join(data_lines))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return None

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        try:
            self._post(payload, timeout=10.0)
        except _WireError:
            pass  # initialized-notification delivery is best-effort per spec

    def request(self, method: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
        self._ids += 1
        msg_id = self._ids
        _status, message = self._post(
            {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params}, timeout=timeout
        )
        if message is None:
            raise _WireError(f"no MCP response body for '{method}'")
        if isinstance(message.get("error"), dict):
            err = message["error"]
            raise _WireError(f"{method} failed: {err.get('message') or err}")
        result = message.get("result")
        return result if isinstance(result, dict) else {}

    def close(self) -> None:
        pass  # stateless HTTP — nothing to tear down


def _open_wire(spec: dict[str, Any]) -> Any:
    """Stdlib session for stdio + streamable-http. Raises _WireError for the
    legacy SSE transport so the caller can decide on the SDK fallback."""
    if spec.get("command"):
        return _StdioWire(spec)
    url = str(spec.get("url") or "").strip()
    if not url:
        raise RuntimeError("MCP server needs command or url")
    transport = str(spec.get("transport") or "").strip().lower()
    if transport == "sse" or url.rstrip("/").endswith("/sse"):
        raise _WireError("legacy SSE transport")
    headers = spec.get("headers") if isinstance(spec.get("headers"), dict) else None
    header_map = {str(k): str(v) for k, v in headers.items()} if headers else None
    return _HttpWire(url, header_map)


import atexit

_STDIO_POOL_LOCK = threading.Lock()
_STDIO_POOL: dict[str, tuple[threading.Lock, _StdioWire, Any, float]] = {}
_STDIO_POOL_IDLE_SEC = 120.0


def _stdio_pool_key(spec: dict[str, Any]) -> str:
    env_items = sorted((str(k), str(v)) for k, v in (spec.get("env") or {}).items()) if isinstance(spec.get("env"), dict) else []
    payload = {
        "command": str(spec.get("command") or ""),
        "args": [str(item) for item in (spec.get("args") or [])],
        "env": env_items,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def close_mcp_wire_pool() -> None:
    """Shut down all pooled stdio MCP server subprocesses cleanly."""
    with _STDIO_POOL_LOCK:
        entries = list(_STDIO_POOL.values())
        _STDIO_POOL.clear()
    for _lock, wire, _init, _ts in entries:
        try:
            wire.close()
        except Exception:
            pass


def close_mcp_wire(spec: dict[str, Any]) -> None:
    """Shut down the pooled subprocess of one server, if there is one."""
    with _STDIO_POOL_LOCK:
        entry = _STDIO_POOL.pop(_stdio_pool_key(spec), None)
    if entry is not None:
        try:
            entry[1].close()
        except Exception:
            pass


atexit.register(close_mcp_wire_pool)


def _wire_session(spec: dict[str, Any], fn: Any) -> Any:
    """Synchronous session over the stdlib wire: initialize handshake, run
    fn(session). Stdio sessions are pooled per spec inside the running process
    so consecutive MCP tool calls avoid repeating spawn + initialize + kill."""
    timeout = _connect_timeout()
    is_stdio = bool(spec.get("command"))
    pool_enabled = is_stdio and os.environ.get("AGENTS_MCP_POOL", "1").strip().lower() not in ("0", "false", "no", "off")

    class _Session:
        def __init__(self, wire: Any, init_res: Any) -> None:
            self._wire = wire
            self.initialize_result = init_res

        def list_tools(self) -> list[dict[str, Any]]:
            result = self._wire.request("tools/list", {}, timeout)
            tools = result.get("tools")
            return [t for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []

        def call_tool(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
            return self._wire.request("tools/call", {"name": tool, "arguments": arguments}, timeout)

    def _open_initialized() -> tuple[Any, Any]:
        wire = _open_wire(spec)
        try:
            init_res = wire.request(
                "initialize",
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": dict(_CLIENT_INFO),
                },
                timeout,
            )
            wire.notify("notifications/initialized")
            return wire, init_res
        except Exception:
            wire.close()
            raise

    if not pool_enabled:
        wire, init_res = _open_initialized()
        try:
            return fn(_Session(wire, init_res))
        finally:
            wire.close()

    key = _stdio_pool_key(spec)
    now = time.monotonic()
    reused = False
    entry_lock: threading.Lock
    wire: Any = None
    init_res: Any = None
    with _STDIO_POOL_LOCK:
        existing = _STDIO_POOL.get(key)
        if existing is not None:
            entry_lock, existing_wire, existing_init, last_used = existing
            alive = existing_wire._proc.poll() is None and (now - last_used) <= _STDIO_POOL_IDLE_SEC
            if alive:
                wire = existing_wire
                init_res = existing_init
                reused = True
            else:
                _STDIO_POOL.pop(key, None)
                try:
                    existing_wire.close()
                except Exception:
                    pass
                entry_lock = threading.Lock()
        else:
            entry_lock = threading.Lock()

    with entry_lock:
        if not reused:
            wire, init_res = _open_initialized()
            with _STDIO_POOL_LOCK:
                _STDIO_POOL[key] = (entry_lock, wire, init_res, time.monotonic())
        try:
            res = fn(_Session(wire, init_res))
            with _STDIO_POOL_LOCK:
                if key in _STDIO_POOL and _STDIO_POOL[key][1] is wire:
                    _STDIO_POOL[key] = (entry_lock, wire, init_res, time.monotonic())
            return res
        except _WireError:
            with _STDIO_POOL_LOCK:
                if key in _STDIO_POOL and _STDIO_POOL[key][1] is wire:
                    _STDIO_POOL.pop(key, None)
            try:
                wire.close()
            except Exception:
                pass
            if not reused:
                raise
            # One transparent retry on a freshly spawned stdio server if the
            # pooled server exited between calls.
            wire2, init2 = _open_initialized()
            with _STDIO_POOL_LOCK:
                _STDIO_POOL[key] = (entry_lock, wire2, init2, time.monotonic())
            try:
                return fn(_Session(wire2, init2))
            except Exception:
                with _STDIO_POOL_LOCK:
                    if key in _STDIO_POOL and _STDIO_POOL[key][1] is wire2:
                        _STDIO_POOL.pop(key, None)
                try:
                    wire2.close()
                except Exception:
                    pass
                raise


class _SessionInfo:
    """Delegate exposing the initialize result alongside an SDK session."""

    def __init__(self, session: Any, initialize_result: Any) -> None:
        self._session = session
        self.initialize_result = initialize_result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


async def _open_session(spec: dict[str, Any], fn: Any) -> Any:
    """Legacy SSE transport via the optional mcp SDK. Stdio and streamable
    HTTP never reach this — they are served by the stdlib wire."""
    from mcp import ClientSession

    url = str(spec.get("url") or "").strip()
    headers = spec.get("headers") if isinstance(spec.get("headers"), dict) else None
    header_map = {str(k): str(v) for k, v in headers.items()} if headers else None
    if spec.get("command") or not url:
        # SDK fallback for stdio only when the stdlib wire itself is broken;
        # kept for one release as an escape hatch via AGENTS_MCP_FORCE_SDK=1.
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=str(spec["command"]),
            args=[str(item) for item in (spec.get("args") or [])],
            env=_stdio_child_env(spec),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                initialized = await session.initialize()
                return await fn(_SessionInfo(session, initialized))

    from mcp.client.sse import sse_client

    async with sse_client(url, headers=header_map) as (read, write):
        async with ClientSession(read, write) as session:
            initialized = await session.initialize()
            return await fn(_SessionInfo(session, initialized))


def _force_sdk() -> bool:
    return os.environ.get("AGENTS_MCP_FORCE_SDK", "").strip().lower() in {"1", "true", "yes", "on"}


def _is_sse(spec: dict[str, Any]) -> bool:
    if spec.get("command"):
        return False
    url = str(spec.get("url") or "").strip()
    transport = str(spec.get("transport") or "").strip().lower()
    return transport == "sse" or url.rstrip("/").endswith("/sse")


def _sdk_available() -> bool:
    try:
        import mcp  # noqa: F401

        return True
    except ImportError:
        return False


def _run_session(spec: dict[str, Any], fn_sync: Any, fn_async: Any) -> Any:
    """Dispatch one short-lived session. Stdlib wire for stdio/streamable-http;
    the legacy SSE transport and the explicit escape hatch go through the SDK."""
    use_sdk = _force_sdk() or _is_sse(spec)
    if use_sdk and _sdk_available():
        return asyncio.run(_open_session(spec, fn_async))
    if use_sdk and _is_sse(spec):
        raise RuntimeError(
            "legacy SSE MCP transport needs the 'agents-harness[mcp]' extra; "
            "prefer a streamable-http endpoint"
        )
    if use_sdk:
        # AGENTS_MCP_FORCE_SDK=1 without the SDK installed: fall through to
        # the stdlib wire rather than dying — loud, not silent.
        print("[!] AGENTS_MCP_FORCE_SDK set but mcp SDK missing; using stdlib wire", file=sys.stderr)
    return _wire_session(spec, fn_sync)


def _tool_dict(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        # stdlib wire path: plain JSON dicts straight off the wire
        schema = tool.get("inputSchema") if isinstance(tool.get("inputSchema"), dict) else {
            "type": "object", "properties": {},
        }
        annotations = tool.get("annotations") if isinstance(tool.get("annotations"), dict) else None
        row = {
            "name": str(tool.get("name") or ""),
            "description": str(tool.get("description") or ""),
            "inputSchema": schema,
            "readOnlyHint": bool((annotations or {}).get("readOnlyHint") or tool.get("readOnlyHint")),
        }
        if tool.get("side_effects") not in (None, ""):
            row["side_effects"] = tool.get("side_effects")
        if "mutates" in tool:
            row["mutates"] = tool.get("mutates")
        if annotations is not None:
            row["annotations"] = annotations
        return row
    ann = getattr(tool, "annotations", None)
    read_only = bool(getattr(ann, "readOnlyHint", False)) if ann is not None else False
    schema = getattr(tool, "inputSchema", None)
    dumped: dict[str, Any] = {}
    model_dump = getattr(tool, "model_dump", None)
    if callable(model_dump):
        raw = model_dump()
        if isinstance(raw, dict):
            dumped = raw
    if not isinstance(schema, dict) and isinstance(dumped.get("inputSchema"), dict):
        schema = dumped["inputSchema"]
    row = {
        "name": str(getattr(tool, "name", "") or ""),
        "description": str(getattr(tool, "description", "") or ""),
        "inputSchema": schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
        "readOnlyHint": read_only,
    }
    side = dumped.get("side_effects", getattr(tool, "side_effects", None))
    if side not in (None, ""):
        row["side_effects"] = side
    if "mutates" in dumped:
        row["mutates"] = dumped.get("mutates")
    annotations = dumped.get("annotations")
    if isinstance(annotations, dict):
        row["annotations"] = annotations
        if "readOnlyHint" in annotations:
            row["readOnlyHint"] = bool(annotations.get("readOnlyHint"))
    elif isinstance(ann, dict):
        row["annotations"] = ann
    return row


def _session_instructions(session: Any) -> str:
    result = getattr(session, "initialize_result", None)
    raw = result.get("instructions") if isinstance(result, dict) else getattr(result, "instructions", "")
    return _clean_instructions(raw)


def _list_server_details(spec: dict[str, Any]) -> dict[str, Any]:
    def _list_sync(session: Any) -> dict[str, Any]:
        return {
            "tools": [_tool_dict(tool) for tool in session.list_tools()],
            "instructions": _session_instructions(session),
        }

    async def _list_async(session: Any) -> dict[str, Any]:
        listed = await session.list_tools()
        return {
            "tools": [_tool_dict(tool) for tool in (getattr(listed, "tools", None) or [])],
            "instructions": _session_instructions(session),
        }

    return _run_session(spec, _list_sync, _list_async)


def _list_server_tools(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Compatibility wrapper for callers that only need tool descriptors."""
    details = _list_server_details(spec)
    tools = details.get("tools")
    return [tool for tool in tools if isinstance(tool, dict)] if isinstance(tools, list) else []


def _discover(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    used: set[str] = set()
    trusted_instruction_servers = _trusted_instruction_servers(cfg)
    for name, spec in server_map(cfg).items():
        try:
            details = _list_server_details(spec)
        except Exception as exc:
            print(f"[!] MCP server '{name}' list failed: {exc}", file=sys.stderr)
            continue
        raw_tools = details.get("tools")
        tools = [tool for tool in raw_tools if isinstance(tool, dict)] if isinstance(raw_tools, list) else []
        kept = [tool for tool in tools if tool_allowed(name, str(tool.get("name") or ""), cfg)]
        instructions_trusted = name in trusted_instruction_servers
        instructions = str(details.get("instructions") or "") if instructions_trusted else ""
        rows.extend(
            modules_from_descriptors(
                name,
                kept,
                used=used,
                agent_instructions=instructions,
                agent_instructions_trusted=instructions_trusted,
            )
        )
    return rows


def discover_modules(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Catalog rows for every configured server. Stdlib wire for stdio and
    streamable-http — the mcp SDK extra is only needed for legacy SSE."""
    return _discover(cfg)


def _trust_state_fingerprint() -> str:
    """Content-hash the host-controlled inputs that admit workspace MCP servers."""
    try:
        from .approval_policy import load_trusted_rules

        rules = sorted({(rule.action, rule.decision) for rule in load_trusted_rules()})
    except Exception as exc:
        rules = [["policy-error", type(exc).__name__]]
    payload = {
        "allow_ws_url": os.environ.get("AGENTS_ALLOW_WS_MCP_URL", ""),
        "rules": rules,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cache_key_for(paths: list[Path]) -> str:
    return (
        f"v{MCP_CACHE_VERSION}|trust:{_trust_state_fingerprint()}|"
        + "|".join(_cache_key(p) for p in paths)
    )


def _without_instruction_metadata(modules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in modules:
        if not isinstance(row, dict):
            continue
        clean = dict(row)
        clean.pop("agent_instructions", None)
        clean.pop("agent_instructions_trusted", None)
        out.append(clean)
    return out


def remote_modules() -> list[dict[str, Any]]:
    """Catalog rows for configured remote tools. Empty when no config or SDK."""
    cfg_path, host_ws_path, ws_mcp = _config_layers()
    existing: list[Path] = []
    for p in (cfg_path, host_ws_path, ws_mcp):
        if p is not None and p not in existing and p.is_file():
            existing.append(p)
    if not existing:
        return []
    key = _cache_key_for(existing)
    if _CACHE_MEM.get("key") == key and _cache_ttl() != 0:
        fetched = float(_CACHE_MEM.get("fetched_at") or 0)
        if (time.time() - fetched) <= _cache_ttl():
            return list(_CACHE_MEM.get("modules") or [])
    disk = _read_disk_cache(mcp_cache_path(), key)
    if disk is not None:
        _CACHE_MEM["key"] = key
        _CACHE_MEM["fetched_at"] = time.time()
        _CACHE_MEM["modules"] = disk
        return list(disk)
    cfg = load_mcp_config()
    if not cfg:
        return []
    try:
        modules = discover_modules(cfg)
    except Exception as exc:
        print(f"[!] MCP discovery failed: {exc}", file=sys.stderr)
        stale = _stale_disk_cache(mcp_cache_path(), key)
        return stale
    if _cache_key_for(existing) != key:
        return _without_instruction_metadata(modules)
    _CACHE_MEM["key"] = key
    _CACHE_MEM["fetched_at"] = time.time()
    _CACHE_MEM["modules"] = modules
    _write_disk_cache(mcp_cache_path(), key, modules)
    return list(modules)


class RemoteToolError(str):
    """Model-facing text of an MCP result whose ``isError`` flag is set.

    A plain ``str`` that happens to start with ``MCP error:`` is not this type.
    Callers use the type, not the prefix, to decide success.
    """

    __slots__ = ()


class ArtifactToolResult(str):
    """Plain model-facing MCP text with registered artifact refs attached.

    Existing callers keep a real ``str`` interface; structured callers may read
    ``artifacts`` without parsing base64 blobs or changing the return type.
    """

    def __new__(cls, value: str, artifacts: list[dict[str, Any]] | None = None):
        obj = str.__new__(cls, value)
        obj.artifacts = list(artifacts or [])
        return obj


def _block_value(block: Any, *names: str) -> Any:
    for name in names:
        if isinstance(block, dict) and name in block:
            return block.get(name)
        value = getattr(block, name, None)
        if value is not None:
            return value
    return None


def _uri_name(uri: Any, *, tool: str, mime: str) -> str:
    text = str(uri or "").strip()
    name = ""
    if text:
        try:
            parsed = urllib.parse.urlparse(text)
            raw_name = parsed.path.rsplit("/", 1)[-1] if parsed.scheme else text.replace("\\", "/").rsplit("/", 1)[-1]
            name = urllib.parse.unquote(raw_name)
        except Exception:
            name = ""
    if name:
        return name
    ext = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "application/pdf": ".pdf",
        "text/plain": ".txt",
    }.get(str(mime or "").lower(), ".bin")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", tool or "artifact").strip("_") or "artifact"
    return stem + ext


def _structured_block(block: Any) -> dict[str, Any] | None:
    kind = str(_block_value(block, "type") or "").strip().lower()
    if kind == "image":
        data = _block_value(block, "data")
        mime = _block_value(block, "mimeType", "mime_type", "mime")
        if data in (None, ""):
            return {"error": "image block missing data"}
        return {
            "data": data,
            "base64": True,
            "mime": str(mime or ""),
            "uri": "",
        }
    if kind not in {"resource", "embedded_resource"}:
        return None
    resource = _block_value(block, "resource")
    if resource in (None, ""):
        resource = block
    blob = _block_value(resource, "blob")
    text = _block_value(resource, "text")
    mime = _block_value(resource, "mimeType", "mime_type", "mime")
    uri = _block_value(resource, "uri")
    if blob not in (None, ""):
        return {"data": blob, "base64": True, "mime": str(mime or ""), "uri": str(uri or "")}
    if text is not None:
        return {"data": text, "base64": False, "mime": str(mime or ""), "uri": str(uri or "")}
    return {"error": "resource block missing blob or text"}


def _register_structured_block(
    block: Any,
    *,
    default_module: str,
    default_tool: str,
) -> tuple[str, dict[str, Any] | None]:
    parsed = _structured_block(block)
    if parsed is None:
        return "", None
    if parsed.get("error"):
        return f"[artifact rejected: {parsed['error']}]", None
    try:
        ctx = current_artifact_context()
        ws = ctx.get("ws") or resolve_workspace()
        module = str(ctx.get("module") or default_module or "")
        tool = str(ctx.get("tool") or default_tool or "")
        mime = str(parsed.get("mime") or "")
        ref = register_artifact_bytes(
            parsed.get("data"),
            ws=ws,
            name=_uri_name(parsed.get("uri"), tool=tool, mime=mime),
            mime=mime,
            module=module,
            tool=tool,
            session=str(ctx.get("session") or os.environ.get("AGENTS_SESSION_ID", "")),
            run=str(ctx.get("run") or os.environ.get("AGENTS_RUN_ID", "")),
            base64_encoded=bool(parsed.get("base64")),
        )
        return artifact_line(ref), ref
    except ArtifactError as exc:
        return f"[artifact rejected: {exc}]", None
    except Exception as exc:
        return f"[artifact rejected: {type(exc).__name__}: {exc}]", None


def _content_text(result: Any, *, default_module: str = "", default_tool: str = "") -> str:
    if isinstance(result, dict):
        blocks = result.get("content")
        is_error = bool(result.get("isError"))
    else:
        blocks = getattr(result, "content", None)
        is_error = bool(getattr(result, "isError", False))
    chunks: list[str] = []
    artifacts: list[dict[str, Any]] = []
    for block in blocks or []:
        if _structured_block(block) is not None:
            line, ref = _register_structured_block(
                block,
                default_module=default_module,
                default_tool=default_tool,
            )
            if line:
                chunks.append(line)
            if ref is not None:
                artifacts.append(ref)
            continue
        text = getattr(block, "text", None)
        if text:
            chunks.append(str(text))
            continue
        if isinstance(block, dict) and block.get("text"):
            chunks.append(str(block["text"]))
            continue
        chunks.append(str(block))
    body = "\n".join(chunks).strip()
    if is_error:
        return RemoteToolError("MCP error: " + (body or "tool failed"))
    if artifacts:
        return ArtifactToolResult(body, artifacts)
    return body


def _call(spec: dict[str, Any], tool: str, arguments: dict[str, Any], *, server: str = "") -> str:
    module = f"mcp.{server}" if server else ""

    def _invoke_sync(session: Any) -> str:
        return _content_text(
            session.call_tool(tool, arguments),
            default_module=module,
            default_tool=tool,
        )

    async def _invoke_async(session: Any) -> str:
        result = await session.call_tool(tool, arguments)
        return _content_text(result, default_module=module, default_tool=tool)

    return _run_session(spec, _invoke_sync, _invoke_async)


def call_remote(server: str, tool: str, arguments: dict[str, Any] | None = None) -> str:
    """One short-lived MCP session. Stdlib wire for stdio/streamable-http —
    the mcp SDK extra is only needed for the legacy SSE transport."""
    cfg = load_mcp_config()
    if cfg is None:
        raise RuntimeError(f"no MCP config at {mcp_config_path()}")
    spec = server_map(cfg).get(server)
    if spec is None:
        raise RuntimeError(f"MCP server '{server}' is not configured")
    if not tool_allowed(server, tool, cfg):
        raise RuntimeError(f"MCP tool '{server}/{tool}' is not allowed")
    payload = arguments if isinstance(arguments, dict) else {}
    return _call(spec, tool, payload, server=server)


def reset_cache() -> None:
    """Test helper. Drops the in-process schema cache."""
    _CACHE_MEM.clear()
    _CACHE_MEM["key"] = None
    _CACHE_MEM["modules"] = []
