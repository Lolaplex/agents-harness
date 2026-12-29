"""Completion providers. Same JSON shape as Cordis modules; not shell verbs.

The loop talks to `kind=openai_compat` (or `echo`) through one interface so
another LLM is another provider file, not a fork of loop.py.
"""

from __future__ import annotations

import http.client
import io
import json
import os
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from agents_workspace import resolve_secret

from .executor import load_manifest

PROVIDERS_DIR = Path(__file__).parent / "providers"


def _provider_dirs(primary: Path | None = None) -> list[Path]:
    """Package providers first; host dir and AGENTS_PROVIDERS_DIR overlay by name.

    Machine URLs and tokens live in overlays (``<host>/providers``,
    lolaplex-sandbox), not in the clone. Later dirs win on name collision;
    an explicit AGENTS_PROVIDERS_DIR is the strongest pick.
    """
    dirs = [primary or PROVIDERS_DIR]
    overlays = []
    try:
        from agents_workspace import Host

        host = Host.from_env()
        overlays.append(host.dir / "providers")
        try:
            from .mcp_client import _resolve_ws_no_create

            ws = _resolve_ws_no_create()
        except Exception:
            ws = None
        if ws is not None:
            overlays.append(host.dir / "providers" / f"ws-{ws.id}")
    except Exception:
        pass
    extra = os.environ.get("AGENTS_PROVIDERS_DIR", "").strip()
    if extra:
        overlays.append(Path(extra))
    seen = {d.resolve() for d in dirs}
    for overlay in overlays:
        if overlay.resolve() not in seen:
            seen.add(overlay.resolve())
            dirs.append(overlay)
    return dirs


@dataclass
class CompletionRequest:
    messages: list[dict[str, Any]]
    model: str = ""
    tools: list[dict[str, Any]] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    on_status: Callable[[str], None] | None = None
    on_delta: Callable[[str], None] | None = None
    on_thought: Callable[[str], None] | None = None


@dataclass
class CompletionResult:
    text: str
    tool_calls: list[Any] | None = None
    raw: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None


def _non_neg_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int) and val >= 0:
        return val
    return None


def normalize_usage(raw_usage: Any, *, model: str = "") -> dict[str, Any] | None:
    """Normalize OpenAI / Anthropic usage dicts into a unified shape."""
    if not isinstance(raw_usage, dict):
        return None
    tokens_in = _non_neg_int(raw_usage.get("prompt_tokens"))
    if tokens_in is None:
        tokens_in = _non_neg_int(raw_usage.get("input_tokens"))
    tokens_out = _non_neg_int(raw_usage.get("completion_tokens"))
    if tokens_out is None:
        tokens_out = _non_neg_int(raw_usage.get("output_tokens"))
    if tokens_in is None and tokens_out is None:
        return None
    raw_cost = raw_usage.get("est_cost_usd")
    if raw_cost is None:
        raw_cost = raw_usage.get("cost")
    est_cost: float | None = None
    if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) and raw_cost >= 0:
        est_cost = float(raw_cost)
    return {
        "tokens_in": tokens_in or 0,
        "tokens_out": tokens_out or 0,
        "est_cost_usd": est_cost,
        "model": model or str(raw_usage.get("model") or ""),
    }


# Transient upstream statuses retried before the first byte. Nothing has
# streamed to the user yet, so a retry cannot duplicate output.
RETRY_STATUSES = frozenset({429, 502, 503, 504})
DEFAULT_RETRIES = 2
RETRY_BASE_SEC = 1.0
RETRY_MAX_SEC = 10.0
_sleep = time.sleep  # patched in tests


def _retry_delay(err: urllib.error.HTTPError, attempt: int) -> float:
    """Retry-After (delta-seconds or HTTP-date) when sane, else
    exponential backoff; capped."""
    delay = RETRY_BASE_SEC * (2 ** attempt)
    try:
        hdr = (err.headers or {}).get("Retry-After") if err.headers else None
        raw = str(hdr).strip() if hdr is not None else ""
        if raw:
            try:
                delay = float(raw)
            except ValueError:
                from email.utils import parsedate_to_datetime

                when = parsedate_to_datetime(raw)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                delay = (when - datetime.now(timezone.utc)).total_seconds()
    except (TypeError, ValueError, IndexError, OverflowError):
        pass
    return max(0.0, min(RETRY_MAX_SEC, delay))


_ORIG_URLOPEN = urllib.request.urlopen


class _PooledHTTPResponse:
    """File-like adapter over http.client.HTTPResponse that returns its
    keep-alive connection to the pool when closed cleanly."""

    def __init__(
        self,
        pool: "_KeepAlivePool",
        key: tuple[str, str, int],
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        url: str,
    ) -> None:
        self._pool = pool
        self._key = key
        self._conn: http.client.HTTPConnection | None = conn
        self._resp = resp
        self.status = resp.status
        self.code = resp.status
        self.headers = resp.headers
        self.url = url
        self.fp = resp.fp

    def read(self, amt: int | None = None) -> bytes:
        return self._resp.read(amt)

    def readline(self, limit: int = -1) -> bytes:
        if limit < 0:
            return self._resp.readline()
        return self._resp.readline(limit)

    def geturl(self) -> str:
        return self.url

    def close(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is None:
            return
        reusable = (
            not self._resp.will_close
            and self._resp.isclosed()
            and conn.sock is not None
        )
        if reusable:
            self._pool.release(self._key, conn)
        else:
            try:
                self._resp.close()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass

    def __enter__(self) -> "_PooledHTTPResponse":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class _KeepAlivePool:
    """Minimal stdlib thread-safe HTTP/HTTPS keep-alive connection pool.

    Reuses persistent TCP+TLS sockets across consecutive LLM round-trips in
    multi-tool turns and resident in-process fast turns without adding any
    non-stdlib dependency.
    """

    def __init__(self, max_per_origin: int = 6, max_idle_sec: float = 55.0) -> None:
        self._lock = threading.Lock()
        self._max = max_per_origin
        self._max_idle = max_idle_sec
        self._idle: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
        self._ssl_ctx: ssl.SSLContext | None = None

    def _context(self) -> ssl.SSLContext:
        if self._ssl_ctx is None:
            self._ssl_ctx = ssl.create_default_context()
        return self._ssl_ctx

    def acquire(self, scheme: str, host: str, port: int, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.get(key)
            while bucket:
                conn, ts = bucket.pop()
                if now - ts <= self._max_idle and conn.sock is not None:
                    try:
                        conn.sock.settimeout(timeout)
                        return conn, True
                    except OSError:
                        pass
                try:
                    conn.close()
                except Exception:
                    pass
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=self._context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        return conn, False

    def release(self, key: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.setdefault(key, [])
            if len(bucket) >= self._max:
                try:
                    conn.close()
                except Exception:
                    pass
                return
            bucket.append((conn, now))

    def close_all(self) -> None:
        with self._lock:
            buckets = list(self._idle.values())
            self._idle.clear()
        for bucket in buckets:
            for conn, _ts in bucket:
                try:
                    conn.close()
                except Exception:
                    pass

    def request(self, http_req: urllib.request.Request, timeout: float) -> _PooledHTTPResponse:
        parsed = urllib.parse.urlsplit(http_req.full_url)
        scheme = (parsed.scheme or "https").lower()
        host = parsed.hostname or ""
        port = parsed.port or (443 if scheme == "https" else 80)
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"
        headers = {k: v for k, v in http_req.header_items()}
        headers.setdefault("Connection", "keep-alive")
        headers.setdefault("Host", parsed.netloc)
        body = http_req.data
        method = http_req.get_method()
        key = (scheme, host, port)

        for tried_stale in (False, True):
            conn, reused = self.acquire(scheme, host, port, timeout)
            try:
                conn.request(method, target, body=body, headers=headers)
                resp = conn.getresponse()
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                ConnectionResetError,
                BrokenPipeError,
            ):
                try:
                    conn.close()
                except Exception:
                    pass
                if reused and not tried_stale:
                    continue
                raise
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                raise

            if resp.status >= 400:
                err_body = resp.read()
                err_headers = resp.headers
                if not resp.will_close and resp.isclosed() and conn.sock is not None:
                    self.release(key, conn)
                else:
                    try:
                        conn.close()
                    except Exception:
                        pass
                raise urllib.error.HTTPError(
                    http_req.full_url,
                    resp.status,
                    resp.reason,
                    err_headers,
                    io.BytesIO(err_body),
                )
            return _PooledHTTPResponse(self, key, conn, resp, http_req.full_url)
        raise RuntimeError("unreachable")


_HTTP_POOL = _KeepAlivePool()


def _use_keepalive_pool(url: str) -> bool:
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return False
    if os.environ.get("AGENTS_HTTP_KEEPALIVE", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if any(os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")):
        return False
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    return scheme in ("http", "https")


def _open_with_retry(http_req, timeout: float, retries: int,
                     on_status: Callable[[str], None] | None = None):
    """HTTP open with keep-alive pooling and up to ``retries`` retries on 429/502/503/504.

    Only the request open is retried (status line not yet consumed), never
    a response that already started streaming.
    """
    use_pool = _use_keepalive_pool(getattr(http_req, "full_url", ""))
    attempt = 0
    while True:
        try:
            if use_pool:
                return _HTTP_POOL.request(http_req, timeout=timeout)
            return urllib.request.urlopen(http_req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUSES or attempt >= retries:
                raise
            delay = _retry_delay(e, attempt)
            try:
                e.close()
            except Exception:
                pass
            attempt += 1
            if on_status:
                on_status(f"provider HTTP {e.code}, retry {attempt}/{retries} in {delay:.0f}s")
            _sleep(delay)


class Provider(Protocol):
    name: str
    kind: str

    def complete(self, req: CompletionRequest) -> CompletionResult:
        ...


def _warn_plaintext_api_key(
    manifest: dict[str, Any], *, path: Path | None = None, stacklevel: int = 3
) -> None:
    raw = str(manifest.get("api_key") or "").strip()
    if not raw:
        return
    name = str(manifest.get("name") or (path.stem if path is not None else "unknown"))
    loc = f"{name!r} ({path})" if path is not None else f"{name!r}"
    warnings.warn(
        f"Provider manifest {loc} contains plaintext 'api_key'; "
        "migrate to 'key_env' and store the secret in the host secret vault "
        "(plaintext 'api_key' is deprecated and will be removed after one release).",
        UserWarning,
        stacklevel=stacklevel,
    )


def load_provider(path: Path) -> dict[str, Any]:
    data = load_manifest(path)
    data.setdefault("kind", "openai_compat")
    data.setdefault("when", "on_request")
    data.setdefault("cadence", "on_request")
    _warn_plaintext_api_key(data, path=path)
    return data


def list_providers(providers_dir: Path | None = None) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    dirs = [providers_dir] if providers_dir is not None else _provider_dirs()
    for folder in dirs:
        if folder is None or not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            row = load_provider(path)
            seen[str(row["name"])] = row
    return list(seen.values())


def find_provider(name: str, providers_dir: Path | None = None) -> dict[str, Any] | None:
    needle = name.strip().lower()
    for row in list_providers(providers_dir):
        if row["name"].lower() == needle:
            return row
    return None


def message_text(content: Any) -> str:
    """Plain text from a string message or a vision content-part list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        bits: list[str] = []
        for part in content:
            if isinstance(part, str):
                bits.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                bits.append(str(part.get("text") or ""))
        return "\n".join(bit for bit in bits if bit)
    return str(content or "")


class EchoProvider:
    """Test double. Same complete() shape; returns the last user text."""

    name = "echo"
    kind = "echo"

    def complete(self, req: CompletionRequest) -> CompletionResult:
        text = ""
        for msg in reversed(req.messages):
            if msg.get("role") == "user":
                text = message_text(msg.get("content") or "")
                break
        text = text or "(echo)"
        if req.on_status:
            req.on_status("thinking...")
        if req.on_delta:
            req.on_delta(text)
        return CompletionResult(text=text)


class ScriptedToolProvider:
    """First complete() is a tool call. After a tool result, echo that stdout.

    Used by lolaplex-sandbox to prove a skill/tool turn through the loop without
    an LLM. Overlay JSON may set tool_name and tool_arguments.query.
    """

    kind = "scripted"

    def __init__(self, manifest: dict[str, Any]):
        self.name = str(manifest.get("name") or "scripted.tool")
        self.tool_name = str(manifest.get("tool_name") or "mcp.memory.search")
        self.tool_arguments = dict(manifest.get("tool_arguments") or {})

    def complete(self, req: CompletionRequest) -> CompletionResult:
        if req.on_status:
            req.on_status("thinking...")
        for msg in reversed(req.messages):
            if msg.get("role") == "tool":
                text = str(msg.get("content") or "")
                if req.on_delta:
                    req.on_delta(text)
                return CompletionResult(text=text)
        query = str(self.tool_arguments.get("query") or "").strip()
        if not query:
            for msg in reversed(req.messages):
                if msg.get("role") == "user":
                    query = message_text(msg.get("content") or "")
                    break
        job_name = str(self.tool_arguments.get("name") or "mcp.memory.search")
        job_args = dict(self.tool_arguments.get("arguments") or {})
        # "verbatim_arguments": pass job_args untouched — non-query tools
        # (e.g. mcp.terminal.run's argv) reject the injected "query" key.
        if "query" not in job_args and not self.tool_arguments.get("verbatim_arguments"):
            job_args["query"] = query.strip()
        payload = {"name": job_name, "arguments": job_args}
        return CompletionResult(
            text="",
            tool_calls=[
                {
                    "id": "scripted_1",
                    "type": "function",
                    "function": {
                        "name": self.tool_name,
                        "arguments": json.dumps(payload, ensure_ascii=False),
                    },
                }
            ],
        )


def _accumulate_tool_calls(tools: dict[int, dict[str, Any]], calls: Any) -> None:
    if not calls:
        return
    for i, tc in enumerate(calls):
        if not isinstance(tc, dict):
            continue
        idx = int(tc["index"]) if tc.get("index") is not None else i
        slot = tools.setdefault(
            idx,
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if tc.get("id"):
            slot["id"] = tc["id"]
        if tc.get("type"):
            slot["type"] = tc["type"]
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["function"]["name"] = fn["name"]
        if "arguments" in fn and fn["arguments"] is not None:
            args = fn["arguments"]
            slot["function"]["arguments"] += (
                args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            )
        # Vendor extras must round-trip verbatim: Gemini attaches
        # extra_content.google.thought_signature to functionCall parts and
        # 400s on the next request if it is missing.
        for key, value in tc.items():
            if key not in ("index", "id", "type", "function") and value is not None:
                slot[key] = value
        for key, value in fn.items():
            if key not in ("name", "arguments") and value is not None:
                slot["function"][key] = value


DEFAULT_MAX_TOKENS = 32_000
SMALL_MAX_TOKENS = 4096


def _limit_error(text: str) -> bool:
    low = text.lower()
    return any(part in low for part in ("max_tokens", "max_completion_tokens", "in the completion", "in the output"))


class _ThoughtTags:
    """Takes ``<thought>…</thought>`` at the start of an answer apart, also
    when a tag arrives in pieces. Later in the answer the tag is plain text."""

    OPEN, CLOSE = "<thought>", "</thought>"

    def __init__(self) -> None:
        self.state = "start"
        self.held = ""

    def feed(self, piece: str, marked: bool = False) -> tuple[str, str]:
        """``(thinking, answer)`` that ``piece`` completes."""
        if marked:
            return piece.replace(self.OPEN, "").replace(self.CLOSE, ""), ""
        if self.state == "answer":
            return "", piece
        text = self.held + piece
        self.held = ""
        if self.state == "start":
            head = text.lstrip()
            if head.startswith(self.OPEN):
                self.state, text = "thinking", head[len(self.OPEN):]
            elif head.startswith(self.CLOSE):
                self.state = "answer"
                return "", head[len(self.CLOSE):]
            elif self.OPEN.startswith(head) or self.CLOSE.startswith(head):
                self.held = text
                return "", ""
            else:
                self.state = "answer"
                return "", text
        thinking, closed, answer = text.partition(self.CLOSE)
        if closed:
            self.state = "answer"
            return thinking, answer
        for size in range(min(len(self.CLOSE) - 1, len(text)), 0, -1):
            if self.CLOSE.startswith(text[-size:]):
                self.held = text[-size:]
                return text[:-size], ""
        return text, ""

    def rest(self) -> tuple[str, str]:
        held, self.held = self.held, ""
        return (held, "") if self.state == "thinking" else ("", held)


def _is_google(url: str) -> bool:
    return (urllib.parse.urlsplit(url).hostname or "").endswith("generativelanguage.googleapis.com")


def _google_thinking(body: dict[str, Any], model: str) -> None:
    """Say the thinking level the way Google reads it, and ask to see the
    thinking. Unasked, Google stays silent until the thinking is over."""
    reasoning = body.pop("reasoning", None)
    if "extra_body" in body or "reasoning_effort" in body:
        return
    level = reasoning if isinstance(reasoning, dict) else {}
    effort = str(level.get("effort") or "")
    budgets = "gemini-2.5" in model
    config: dict[str, Any] = {}
    if level.get("enabled") is False:
        if budgets:
            config["thinking_budget"] = 128 if "pro" in model else 0
        else:
            config["thinking_level"] = "low"
    else:
        config["include_thoughts"] = True
        if effort and budgets:
            config["thinking_budget"] = {"low": 1024, "medium": 8192}.get(effort, 24576)
        elif effort:
            config["thinking_level"] = effort
    body["extra_body"] = {"google": {"thinking_config": config}}


def consume_sse(
    lines: Iterable[bytes | str],
    *,
    on_delta: Callable[[str], None] | None = None,
    on_thought: Callable[[str], None] | None = None,
    thought_tags: bool = False,
) -> tuple[str, list[Any] | None, dict[str, Any]]:
    """Fold an OpenAI-compat SSE stream into text + tool_calls.

    Hang detection is the caller's socket idle timeout between lines, not a
    wall-clock budget for the whole generation.
    """
    text_parts: list[str] = []
    tools: dict[int, dict[str, Any]] = {}
    usage_raw: dict[str, Any] | None = None
    finish = ""
    n = 0
    tags = _ThoughtTags() if thought_tags else None

    def take(thinking: str, answer: str) -> None:
        if thinking and on_thought:
            on_thought(thinking)
        if answer:
            text_parts.append(answer)
            if on_delta:
                on_delta(answer)

    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        n += 1
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage_raw = chunk["usage"]
        choice = (chunk.get("choices") or [{}])[0]
        finish = str(choice.get("finish_reason") or finish)
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning") or delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning and on_thought:
            on_thought(reasoning)
        piece = delta.get("content")
        if piece and tags is not None:
            google = (delta.get("extra_content") or {}).get("google") or {}
            take(*tags.feed(str(piece), marked=google.get("thought") is True))
        elif piece:
            take("", str(piece))
        _accumulate_tool_calls(tools, delta.get("tool_calls"))
        msg = choice.get("message") or {}
        if msg.get("content") and not text_parts:
            text_parts.append(str(msg["content"]))
        _accumulate_tool_calls(tools, msg.get("tool_calls"))
    if tags is not None:
        take(*tags.rest())
    tool_list = [tools[i] for i in sorted(tools)] or None
    meta: dict[str, Any] = {"sse_chunks": n}
    if usage_raw is not None:
        meta["usage"] = usage_raw
    if finish:
        meta["finish_reason"] = finish
    text = "".join(text_parts)
    # The rest of a cut-off answer follows: the space at the cut belongs to it.
    return (text.lstrip() if finish == "length" else text.strip()), tool_list, meta


def _set_socket_timeout(resp: Any, seconds: float) -> None:
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None) if fp is not None else None
    sock = getattr(raw, "_sock", None) if raw is not None else None
    if sock is not None:
        sock.settimeout(seconds)


def _iter_sse_lines(resp: Any, idle_sec: float):
    first = True
    while True:
        line = resp.readline()
        if not line:
            break
        if first:
            first = False
            _set_socket_timeout(resp, idle_sec)
        yield line


_REASONING_MANDATORY: set[tuple[str, str]] = set()
_REASONING_ERROR_MARKERS = (
    "mandatory",
    "cannot be disabled",
    "not supported",
    "unsupported",
    "invalid",
)


def _canonical_base_url(url: str) -> str:
    base = str(url or "").rstrip("/")
    suffix = "/chat/completions"
    if base.endswith(suffix):
        base = base[: -len(suffix)]
    return base


def _model_caps_path() -> Path | None:
    try:
        from agents_workspace import Host

        return Host.from_env().cache / "model_caps.json"
    except Exception:
        return None


def _read_model_caps(path: Path) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}, []
    if not isinstance(raw, dict):
        return {}, []
    rows: list[tuple[str, str]] = []
    entries = raw.get("reasoning_mandatory")
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            base = _canonical_base_url(str(entry.get("base_url") or ""))
            model = str(entry.get("model") or "").strip()
            if base and model:
                rows.append((base, model))
    return raw, rows


def _load_reasoning_mandatory_caps() -> None:
    path = _model_caps_path()
    if path is None:
        return
    _, rows = _read_model_caps(path)
    _REASONING_MANDATORY.update(rows)


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp_name = ""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except Exception:
                pass


def _remember_reasoning_mandatory(base_url: str, model: str) -> None:
    key = (_canonical_base_url(base_url), str(model or "").strip())
    if not key[0] or not key[1]:
        return
    _REASONING_MANDATORY.add(key)
    path = _model_caps_path()
    if path is None:
        return
    try:
        raw, rows = _read_model_caps(path)
        merged = sorted(set(rows) | {key})
        data = dict(raw) if isinstance(raw, dict) else {}
        data["version"] = 1
        data["reasoning_mandatory"] = [
            {"base_url": base, "model": model_name} for base, model_name in merged
        ]
        _write_json_atomic(path, data)
    except Exception:
        pass


def _reasoning_mandatory_known(base_url: str, model: str) -> bool:
    key = (_canonical_base_url(base_url), str(model or "").strip())
    if key in _REASONING_MANDATORY:
        return True
    try:
        _load_reasoning_mandatory_caps()
    except Exception:
        pass
    return key in _REASONING_MANDATORY


def _disabling_reasoning_dict(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("enabled") is False:
        return True
    return str(value.get("effort") or "").strip().lower() == "none"


def _reasoning_disable_present(body: dict[str, Any]) -> bool:
    if _disabling_reasoning_dict(body.get("reasoning")):
        return True
    return str(body.get("reasoning_effort") or "").strip().lower() == "none"


def _strip_reasoning_disable(body: dict[str, Any]) -> dict[str, Any]:
    clean = dict(body)
    if _disabling_reasoning_dict(clean.get("reasoning")):
        clean.pop("reasoning", None)
    if str(clean.get("reasoning_effort") or "").strip().lower() == "none":
        clean.pop("reasoning_effort", None)
    return clean


def _reasoning_capability_error(text: str) -> bool:
    lowered = str(text or "").lower()
    return "reasoning" in lowered and any(
        marker in lowered for marker in _REASONING_ERROR_MARKERS
    )


MODELS_RESPONSE_MAX_BYTES = 4 * 1024 * 1024
MODELS_MAX_COUNT = 1000


def _manifest_headers(manifest: dict[str, Any]) -> dict[str, str]:
    """Optional static HTTP headers from a provider manifest (e.g. anthropic-version)."""
    raw = manifest.get("headers")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            continue
        name = k.strip()
        val = v.strip()
        if not name or not val or "\r" in name or "\n" in name or "\r" in val or "\n" in val:
            continue
        if name.lower() in ("authorization", "content-type", "host", "content-length"):
            continue
        out[name] = val
    return out


def fetch_openai_compat_models(manifest: dict[str, Any], timeout: float = 8) -> list[str]:
    """Fetch model ids from an OpenAI-compatible ``GET /models`` endpoint.

    URL and key resolution mirror ``OpenAICompatProvider.complete()``: the
    provider-specific URL env var wins over the manifest URL, and the provider
    key env var (or the generic fallback when none is named) resolves through
    the host secret machinery. Errors deliberately carry status/shape detail
    only, never response bodies or credentials.
    """
    base_url = (
        os.environ.get(manifest.get("url_env") or "LLM_BASE_URL", "")
        or str(manifest.get("url") or "")
    ).rstrip("/")
    if not base_url:
        raise RuntimeError("provider base URL required (url env or manifest url)")
    url = f"{_canonical_base_url(base_url)}/models"
    key = resolve_secret(manifest.get("key_env") or "LLM_API_KEY") or str(
        manifest.get("api_key") or ""
    )
    headers = _manifest_headers(manifest)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    http_req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(http_req, timeout=timeout) as resp:
            chunks = bytearray()
            while len(chunks) <= MODELS_RESPONSE_MAX_BYTES:
                chunk = resp.read(min(65536, MODELS_RESPONSE_MAX_BYTES + 1 - len(chunks)))
                if not chunk:
                    break
                chunks.extend(chunk)
            body = bytes(chunks)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"provider models request failed with HTTP {e.code}") from e
    except (TimeoutError, urllib.error.URLError) as e:
        raise RuntimeError("provider models request failed") from e
    if len(body) > MODELS_RESPONSE_MAX_BYTES:
        raise RuntimeError("provider models response exceeds 4 MiB cap")
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise RuntimeError("provider models response is not valid JSON") from e
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise RuntimeError("provider models response is not OpenAI shape: missing data list")
    models: list[str] = []
    seen: set[str] = set()
    for row in rows:
        model_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(model_id, str):
            raise RuntimeError(
                "provider models response is not OpenAI shape: data entries require string id"
            )
        if model_id in seen:
            continue
        seen.add(model_id)
        models.append(model_id)
        if len(models) >= MODELS_MAX_COUNT:
            break
    return models


def _hoist_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold every system-role entry into a single leading system message.

    Strict chat templates (llama.cpp jinja, e.g. heretic model cards)
    raise 'System message must be at the beginning' when any system entry
    follows history — the loop appends clock/recall/tool-history system
    blocks after assembled turns, so turn 2+ 500s on those servers.
    Order of non-system messages is preserved; content joins with a blank
    line. No system entries → the list passes through untouched.
    """
    sys_parts = [str(m.get("content") or "") for m in messages
                 if m.get("role") == "system"]
    if not sys_parts:
        return messages
    rest = [m for m in messages if m.get("role") != "system"]
    return [{"role": "system", "content": "\n\n".join(sys_parts)}, *rest]


def _preserve_prefix_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep strict single-leading-system compatibility WITHOUT busting KV prefix caches.

    Contiguous leading system messages fold into ``messages[0]`` so the static
    system prompt stays byte-identical across turns. Any dynamic system blocks
    emitted *after* conversation history (``<clock>``, ``recall``,
    ``tool_history``) are prefixed onto the immediately following ``user``
    message instead of mutating ``messages[0]``, preserving both strict
    Jinja/llama.cpp templates (no mid-conversation ``system`` role) and
    cross-turn LLM prompt prefix caching.
    """
    if not any(m.get("role") == "system" for m in messages):
        return messages
    leading_sys: list[str] = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        text = str(messages[idx].get("content") or "")
        if text:
            leading_sys.append(text)
        idx += 1
    out: list[dict[str, Any]] = []
    if leading_sys:
        out.append({"role": "system", "content": "\n\n".join(leading_sys)})
    pending_ctx: list[str] = []
    for msg in messages[idx:]:
        if msg.get("role") == "system":
            text = str(msg.get("content") or "").strip()
            if text:
                pending_ctx.append(text)
            continue
        if pending_ctx and msg.get("role") == "user":
            prefix = "\n\n".join(pending_ctx)
            pending_ctx = []
            content = msg.get("content")
            if isinstance(content, list):
                merged_content = [{"type": "text", "text": prefix}, *content]
            else:
                body = str(content or "")
                merged_content = f"{prefix}\n\n{body}" if body else prefix
            out.append({**msg, "content": merged_content})
        else:
            out.append(msg)
    if pending_ctx:
        tail = "\n\n".join(pending_ctx)
        if out and out[0].get("role") == "system":
            out[0] = {"role": "system", "content": f"{out[0]['content']}\n\n{tail}"}
        else:
            out.insert(0, {"role": "system", "content": tail})
    return out


class OpenAICompatProvider:
    kind = "openai_compat"

    def __init__(self, manifest: dict[str, Any], *, _warn_plaintext: bool = True):
        self.name = str(manifest.get("name") or "openai.default")
        self.manifest = manifest
        if _warn_plaintext:
            _warn_plaintext_api_key(manifest, stacklevel=3)

    def _retries(self) -> int:
        raw = self.manifest.get("retries")
        if raw is None:
            raw = os.environ.get("LLM_RETRIES", "")
        try:
            return max(0, min(5, int(raw))) if str(raw).strip() != "" else DEFAULT_RETRIES
        except (TypeError, ValueError):
            return DEFAULT_RETRIES

    def complete(self, req: CompletionRequest) -> CompletionResult:
        url = (
            os.environ.get(self.manifest.get("url_env") or "LLM_BASE_URL", "")
            or str(self.manifest.get("url") or "")
        ).rstrip("/")
        if url and not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        key = resolve_secret(self.manifest.get("key_env") or "LLM_API_KEY") or str(
            self.manifest.get("api_key") or ""
        )
        model = req.model or os.environ.get(
            self.manifest.get("model_env") or "LLM_MODEL", ""
        ) or str(self.manifest.get("model") or "")
        if not url:
            raise RuntimeError("LLM_BASE_URL required (or provider manifest url)")
        if not model:
            raise RuntimeError("LLM_MODEL required (or provider manifest model)")
        stream = True
        if req.extra and "stream" in req.extra:
            stream = bool(req.extra["stream"])
        body: dict[str, Any] = {
            "model": model,
            "messages": _preserve_prefix_system(req.messages),
            "stream": stream,
        }
        extra = dict(req.extra or {})
        extra.pop("stream", None)

        # Set default temperature to prevent runaway hallucination / token collapse
        if "temperature" not in extra:
            temp_env = os.environ.get("LLM_TEMPERATURE")
            if temp_env is not None:
                try:
                    body["temperature"] = float(temp_env)
                except ValueError:
                    pass
            elif "temperature" in self.manifest:
                body["temperature"] = float(self.manifest["temperature"])
            else:
                body["temperature"] = 0.2

        # Set default max_tokens to prevent infinite generation loops. Writing
        # one file and thinking about it must fit.
        own_limit = False
        if "max_tokens" not in extra:
            max_env = os.environ.get("LLM_MAX_TOKENS")
            if max_env is not None:
                try:
                    body["max_tokens"] = int(max_env)
                except ValueError:
                    pass
            elif "max_tokens" in self.manifest:
                body["max_tokens"] = int(self.manifest["max_tokens"])
            else:
                body["max_tokens"] = DEFAULT_MAX_TOKENS
                own_limit = True

        if req.tools:
            body["tools"] = req.tools
            if "tool_choice" not in extra:
                choice = self.manifest.get("tool_choice")
                body["tool_choice"] = "auto" if choice is None else choice
        if "reasoning" in extra:
            body["reasoning"] = extra.pop("reasoning")
        elif "reasoning" in self.manifest:
            body["reasoning"] = self.manifest["reasoning"]
        reasoning = body.get("reasoning")
        if isinstance(reasoning, dict) and reasoning.get("enabled") is False:
            extra.pop("thinking", None)
        if extra:
            body.update(extra)
        if _reasoning_mandatory_known(url, model) and _reasoning_disable_present(body):
            body = _strip_reasoning_disable(body)

        google = _is_google(url)
        if google:
            _google_thinking(body, model)

        first_byte = float(
            self.manifest.get("first_byte_sec") or self.manifest.get("timeout_sec") or 90
        )
        idle = float(self.manifest.get("idle_sec") or 20)

        def send(payload_body: dict[str, Any]) -> CompletionResult:
            payload = json.dumps(payload_body).encode("utf-8")
            headers = _manifest_headers(self.manifest)
            headers["Content-Type"] = "application/json"
            if key:
                headers["Authorization"] = f"Bearer {key}"
            http_req = urllib.request.Request(
                url, data=payload, headers=headers, method="POST"
            )
            with _open_with_retry(
                http_req, first_byte, self._retries(), req.on_status
            ) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if stream or "text/event-stream" in ctype:
                    text, tool_calls, meta = consume_sse(
                        _iter_sse_lines(resp, idle),
                        on_delta=req.on_delta,
                        on_thought=req.on_thought,
                        thought_tags=google,
                    )
                    return CompletionResult(
                        text=text,
                        tool_calls=tool_calls,
                        raw=meta,
                        usage=normalize_usage(meta.get("usage"), model=model),
                    )
                data = json.loads(resp.read().decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            reasoning = msg.get("reasoning") or msg.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning and req.on_thought:
                req.on_thought(reasoning)
            return CompletionResult(
                text=str(msg.get("content") or "").strip(),
                tool_calls=msg.get("tool_calls") or None,
                raw={**data, "finish_reason": choice.get("finish_reason")},
                usage=normalize_usage(data.get("usage"), model=model),
            )

        if req.on_status:
            req.on_status("thinking...")
        retried_without_reasoning_disable = False
        attempt_body = body
        while True:
            try:
                return send(attempt_body)
            except urllib.error.HTTPError as e:
                err = e.read().decode("utf-8", errors="replace")[:1000]
                if (
                    not retried_without_reasoning_disable
                    and e.code == 400
                    and _reasoning_disable_present(attempt_body)
                    and _reasoning_capability_error(err)
                ):
                    next_body = _strip_reasoning_disable(attempt_body)
                    if next_body != attempt_body:
                        retried_without_reasoning_disable = True
                        _remember_reasoning_mandatory(url, model)
                        if req.on_status:
                            req.on_status(
                                "reasoning mandatory; retrying without reasoning override"
                            )
                        attempt_body = next_body
                        continue
                if google and e.code == 400 and "extra_body" in attempt_body and "think" in err.lower():
                    # This model cannot think, or not at this level.
                    attempt_body = {k: v for k, v in attempt_body.items() if k != "extra_body"}
                    continue
                if own_limit and "max_tokens" in attempt_body and (
                    e.code == 402 or (e.code == 400 and _limit_error(err))
                ):
                    # A small model, or little credit left. The limit was ours.
                    own_limit = False
                    attempt_body = {k: v for k, v in attempt_body.items() if k != "max_tokens"}
                    if e.code == 402:
                        attempt_body["max_tokens"] = SMALL_MAX_TOKENS
                    continue
                raise RuntimeError(f"chat completions HTTP {e.code}: {err}") from e
            except (TimeoutError, urllib.error.URLError) as e:
                reason = getattr(e, "reason", e)
                if not isinstance(reason, TimeoutError) and "timed out" not in str(e).lower():
                    raise
                raise RuntimeError(
                    f"LLM idle/first-byte timeout ({idle}s idle, {first_byte}s first byte); "
                    "generation is not wall-clock capped"
                ) from e


class AcpProvider:
    """Stub ACP peer completer; full Cursor/Antigravity wiring lands later."""

    kind = "acp"

    def __init__(self, manifest: dict[str, Any]):
        self.name = str(manifest.get("name") or "acp.stub")
        self.manifest = manifest
        self.agent = str(manifest.get("agent") or "peer")

    def complete(self, req: CompletionRequest) -> CompletionResult:
        if req.on_status:
            req.on_status("thinking...")
        text = (
            f"[acp stub: {self.name}] peer completer '{self.agent}' is not wired; "
            "configure ACP endpoint or use openai_compat provider."
        )
        if req.on_delta:
            req.on_delta(text)
        return CompletionResult(text=text)


_KINDS = {
    "echo": lambda _m: EchoProvider(),
    "scripted": ScriptedToolProvider,
    "openai_compat": OpenAICompatProvider,
    "acp": AcpProvider,
}


def get_provider(name: str = "", providers_dir: Path | None = None) -> Provider:
    wanted = (name or os.environ.get("LLM_PROVIDER") or "").strip()
    if not wanted:
        try:
            from .model import selected_provider_name

            wanted = selected_provider_name()
        except Exception:
            wanted = ""
    rows = list_providers(providers_dir)
    manifest = None
    from_disk = False
    if wanted:
        needle = wanted.lower()
        manifest = next(
            (r for r in rows if str(r.get("name", "")).lower() == needle),
            None,
        )
        if manifest is None:
            raise KeyError(f"no provider named '{wanted}'")
        from_disk = True
    else:
        manifest = next(
            (r for r in rows if str(r.get("name", "")).lower() == "openai.default"),
            None,
        )
        if manifest is None:
            manifest = next((r for r in rows if r.get("kind") == "openai_compat"), None)
        if manifest is None and rows:
            manifest = rows[0]
        if manifest is not None:
            from_disk = True
        else:
            manifest = {
                "name": "openai.default",
                "kind": "openai_compat",
                "url_env": "LLM_BASE_URL",
                "key_env": "LLM_API_KEY",
                "model_env": "LLM_MODEL",
            }
    kind = str(manifest.get("kind") or "openai_compat")
    factory = _KINDS.get(kind)
    if factory is None:
        raise KeyError(f"unknown provider kind '{kind}'")
    if factory is OpenAICompatProvider and from_disk:
        return OpenAICompatProvider(manifest, _warn_plaintext=False)
    return factory(manifest)
