"""Transient provider retry and ordered fallback policy.

Pure stdlib and dependency-free: providers are only objects with ``complete``;
loop integration supplies provider resolution and sideband emission.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
import urllib.error
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable

from .providers import CompletionRequest, CompletionResult

TRANSIENT_STATUSES = frozenset({429, 502, 503, 504, 529})
NON_RETRYABLE_STATUSES = frozenset({400, 401, 404})
QUOTA_MARKERS = ("rate_limit_exceeded", "rate limit", "insufficient_quota", "quota exceeded")
TRANSIENT_MARKERS = ("overloaded_error", "overloaded", "capacity")
DEFAULT_MAX_RETRY_WAIT_SEC = 60.0
DEFAULT_COOLDOWN_SEC = 300.0

CooldownStore = dict[tuple[str, str], float]
_DEFAULT_COOLDOWNS: CooldownStore = {}
_DEFAULT_LOCK = threading.Lock()


@dataclass(frozen=True)
class ErrorClassification:
    retryable: bool
    quota: bool = False
    status: int | None = None
    retry_after: float | None = None
    reason: str = "non_retryable"
    detail: str = ""


@dataclass(frozen=True)
class FailoverTarget:
    name: str
    model: str = ""
    provider: Any = None


class FailoverExhaustedError(RuntimeError):
    """All configured provider profiles failed with retryable/quota errors."""

    def __init__(self, failures: list[str]):
        self.failures = list(failures)
        super().__init__("all providers exhausted: " + "; ".join(self.failures))


def usage_limit(exc: BaseException, *, now: float | None = None) -> float | None:
    """When the used-up quota behind ``exc`` is back, in epoch seconds.

    0 when the provider does not say, ``None`` when ``exc`` is no usage limit.
    """
    now = time.time() if now is None else now
    info = classify_error(exc)
    text = "\n".join(str(item) for item in _exception_chain(exc))
    cooling = re.search(r"cooldown active for (\d+)s", text)
    if not (info.quota or info.status == 402 or cooling):
        return None
    if info.retry_after is not None:
        return now + info.retry_after
    for item in _exception_chain(exc):
        headers = getattr(item, "headers", None)
        raw = headers.get("X-RateLimit-Reset") if headers is not None else None
        try:
            reset = float(raw or 0)
        except ValueError:
            continue
        # Epoch milliseconds, epoch seconds, or seconds from now.
        reset = reset / 1000 if reset > 1e11 else reset if reset > 1e9 else now + reset if reset > 0 else 0
        if reset > now:
            return reset
    delay = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', text)
    if delay:
        return now + float(delay.group(1))
    return now + int(cooling.group(1)) if cooling else 0.0


def parse_retry_after(raw: Any, *, now: datetime | None = None) -> float | None:
    """Parse Retry-After delta-seconds or HTTP-date into non-negative seconds."""
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        seconds = float(text)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return max(0.0, (when - current).total_seconds())


def _exception_chain(exc: BaseException) -> Iterable[BaseException]:
    seen: set[int] = set()
    stack = [exc]
    while stack:
        item = stack.pop(0)
        if id(item) in seen:
            continue
        seen.add(id(item))
        yield item
        for nxt in (getattr(item, "__cause__", None), getattr(item, "__context__", None)):
            if nxt is not None:
                stack.append(nxt)


def _http_error_body(err: urllib.error.HTTPError) -> str:
    fp = getattr(err, "fp", None)
    pos: int | None = None
    if fp is not None and hasattr(fp, "tell") and hasattr(fp, "seek"):
        try:
            pos = fp.tell()
        except Exception:
            pos = None
    try:
        body = err.read(1000).decode("utf-8", errors="replace")
    except Exception:
        return ""
    finally:
        if pos is not None:
            try:
                fp.seek(pos)
            except Exception:
                pass
    return body


def classify_error(exc: BaseException) -> ErrorClassification:
    """Classify provider failures without treating quota overload as fatal.

    OpenAI-compatible providers in this harness wrap HTTP errors in
    ``RuntimeError`` with the original ``HTTPError`` as ``__cause__``; direct
    test doubles may raise either form. Status codes win over error-string
    markers so a plain 400/401/404 is never hidden by body text.
    """
    status: int | None = None
    retry_after: float | None = None
    parts: list[str] = []
    for item in _exception_chain(exc):
        text = str(item)
        if text:
            parts.append(text)
        if isinstance(item, urllib.error.HTTPError):
            status = int(item.code)
            try:
                raw_retry = item.headers.get("Retry-After") if item.headers else None
            except Exception:
                raw_retry = None
            retry_after = parse_retry_after(raw_retry)
            body = _http_error_body(item)
            if body:
                parts.append(body)
    joined = "\n".join(parts)
    lowered = joined.lower()
    if status is None:
        match = re.search(r"\bhttp(?:\s+error)?\s+(\d{3})\b", lowered)
        if match:
            status = int(match.group(1))
    detail = " ".join(joined.split())[:240]

    if status in NON_RETRYABLE_STATUSES:
        return ErrorClassification(
            retryable=False,
            status=status,
            retry_after=retry_after,
            reason=f"http_{status}",
            detail=detail,
        )
    quota = status == 429 or any(marker in lowered for marker in QUOTA_MARKERS)
    transient_marker = any(marker in lowered for marker in TRANSIENT_MARKERS)
    if status in TRANSIENT_STATUSES or quota or transient_marker:
        if quota:
            reason = "quota" if status != 429 else "rate_limit"
        elif status in (502, 503, 529) or transient_marker:
            reason = "overloaded"
        else:
            reason = "transient"
        return ErrorClassification(
            retryable=True,
            quota=quota,
            status=status,
            retry_after=retry_after,
            reason=reason,
            detail=detail,
        )
    return ErrorClassification(
        retryable=False,
        status=status,
        retry_after=retry_after,
        reason=f"http_{status}" if status is not None else "non_retryable",
        detail=detail,
    )


def parse_fallback_specs(raw: str) -> list[FailoverTarget]:
    """Parse comma-separated ``provider`` or ``provider:model`` fallback specs."""
    out: list[FailoverTarget] = []
    for piece in str(raw or "").split(","):
        spec = piece.strip()
        if not spec:
            continue
        provider, sep, model = spec.partition(":")
        provider = provider.strip()
        if not provider:
            continue
        out.append(FailoverTarget(name=provider, model=model.strip() if sep else ""))
    return out


def env_fallback_specs() -> list[FailoverTarget]:
    return parse_fallback_specs(os.environ.get("AGENTS_FALLBACK_PROVIDERS", ""))


def _env_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "") or default))
    except (TypeError, ValueError):
        return default


def _compact_detail(exc: BaseException, info: ErrorClassification) -> str:
    detail = info.detail or " ".join(str(exc).split())
    return detail[:240] or exc.__class__.__name__


class FailoverPolicy:
    """Bounded same-provider resume plus ordered multi-profile failover."""

    def __init__(
        self,
        primary: Any,
        *,
        fallbacks: list[Any] | tuple[Any, ...] | None = None,
        provider_factory: Callable[[str], Any] | None = None,
        max_retry_wait_sec: float | None = None,
        cooldown_sec: float | None = None,
        sleeper: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
        event_sink: Callable[..., None] | None = None,
        on_status: Callable[[str], None] | None = None,
        cooldowns: CooldownStore | None = None,
        enabled: bool = True,
    ) -> None:
        self.primary = primary
        self.provider_factory = provider_factory
        self.max_retry_wait_sec = max(
            0.0,
            float(max_retry_wait_sec)
            if max_retry_wait_sec is not None
            else _env_float("AGENTS_FAILOVER_MAX_WAIT", DEFAULT_MAX_RETRY_WAIT_SEC),
        )
        self.cooldown_sec = max(
            0.0,
            float(cooldown_sec)
            if cooldown_sec is not None
            else _env_float("AGENTS_FAILOVER_COOLDOWN", DEFAULT_COOLDOWN_SEC),
        )
        self.sleeper = sleeper or time.sleep
        self.clock = clock or time.monotonic
        self.event_sink = event_sink
        self.on_status = on_status
        self.enabled = enabled
        if cooldowns is None:
            self.cooldowns = _DEFAULT_COOLDOWNS
            self._lock = _DEFAULT_LOCK
        else:
            self.cooldowns = cooldowns
            self._lock = threading.Lock()
        raw_fallbacks = env_fallback_specs() if fallbacks is None else list(fallbacks)
        primary_target = self._coerce_target(primary)
        targets = [primary_target] if primary_target is not None else []
        for item in raw_fallbacks:
            target = self._coerce_target(item)
            if target is not None:
                targets.append(target)
        self.targets = targets
        self._resolved: dict[str, Any] = {}

    def _coerce_target(self, item: Any) -> FailoverTarget | None:
        if item is None:
            return None
        if isinstance(item, FailoverTarget):
            return item
        if isinstance(item, str):
            rows = parse_fallback_specs(item)
            return rows[0] if rows else None
        if isinstance(item, dict):
            provider = item.get("instance")
            raw_provider = item.get("provider")
            name = str(item.get("name") or item.get("provider_name") or "")
            if raw_provider is not None and not isinstance(raw_provider, str):
                provider = raw_provider
                name = name or str(getattr(raw_provider, "name", "") or "")
            elif raw_provider:
                name = name or str(raw_provider)
            if not name and provider is not None:
                name = str(getattr(provider, "name", "") or "")
            if not name:
                return None
            return FailoverTarget(name=name, model=str(item.get("model") or ""), provider=provider)
        if isinstance(item, (tuple, list)) and item:
            first = item[0]
            model = str(item[1] or "") if len(item) > 1 else ""
            if isinstance(first, str):
                return FailoverTarget(name=first, model=model)
            return FailoverTarget(
                name=str(getattr(first, "name", "") or first.__class__.__name__),
                model=model,
                provider=first,
            )
        return FailoverTarget(
            name=str(getattr(item, "name", "") or item.__class__.__name__),
            provider=item,
        )

    def _provider_for(self, target: FailoverTarget) -> Any:
        if target.provider is not None:
            return target.provider
        if target.name in self._resolved:
            return self._resolved[target.name]
        if self.provider_factory is None:
            raise KeyError(f"no provider factory for fallback '{target.name}'")
        provider = self.provider_factory(target.name)
        self._resolved[target.name] = provider
        return provider

    @staticmethod
    def _manifest_model(provider: Any) -> str:
        manifest = getattr(provider, "manifest", None)
        if not isinstance(manifest, dict):
            return ""
        env_name = str(manifest.get("model_env") or "")
        return os.environ.get(env_name, "").strip() or str(manifest.get("model") or "")

    def _model_for(
        self,
        target: FailoverTarget,
        provider: Any,
        req: CompletionRequest,
        *,
        primary: bool,
    ) -> str:
        if target.model:
            return target.model
        if primary:
            return str(req.model or "") or self._manifest_model(provider)
        return self._manifest_model(provider)

    def _target_model_hint(self, target: FailoverTarget, req: CompletionRequest) -> str:
        if target.model:
            return target.model
        try:
            provider = self._provider_for(target)
        except Exception:
            return ""
        return self._model_for(target, provider, req, primary=False)

    def _cooldown_remaining(self, key: tuple[str, str]) -> float:
        now = self.clock()
        with self._lock:
            expiry = float(self.cooldowns.get(key, 0.0) or 0.0)
            remaining = expiry - now
            if remaining <= 0:
                self.cooldowns.pop(key, None)
                return 0.0
            return remaining

    def _set_cooldown(self, key: tuple[str, str], seconds: float) -> None:
        if seconds <= 0:
            return
        with self._lock:
            self.cooldowns[key] = self.clock() + seconds

    def _clear_cooldown(self, key: tuple[str, str]) -> None:
        with self._lock:
            self.cooldowns.pop(key, None)

    def _emit(self, event_type: str, **fields: Any) -> None:
        if self.event_sink is not None:
            self.event_sink(event_type, **fields)

    def _status(self, text: str) -> None:
        if self.on_status is not None:
            self.on_status(text)

    @staticmethod
    def _label(name: str, model: str) -> str:
        return f"{name}[{model}]" if model else name

    def _emit_failover(
        self,
        source: FailoverTarget,
        source_model: str,
        dest: FailoverTarget,
        dest_model: str,
        info: ErrorClassification | None,
        *,
        cooldown_sec: float | None = None,
    ) -> None:
        fields: dict[str, Any] = {
            "from_provider": source.name,
            "from_model": source_model,
            "to_provider": dest.name,
            "to_model": dest_model,
            "reason": info.reason if info else "cooldown_active",
        }
        if info and info.status is not None:
            fields["status"] = info.status
        if cooldown_sec is not None:
            fields["cooldown_sec"] = round(cooldown_sec, 3)
        self._emit("provider_failover", **fields)
        self._status(f"provider {source.name} {fields['reason']}; failing over to {dest.name}")

    def complete(self, req: CompletionRequest) -> CompletionResult:
        failures: list[str] = []
        last_error: Exception | None = None

        for index, target in enumerate(self.targets):
            try:
                provider = self._provider_for(target)
            except Exception as exc:
                failures.append(f"{target.name}: provider resolution failed: {exc}")
                if index + 1 < len(self.targets):
                    nxt = self.targets[index + 1]
                    self._emit(
                        "provider_failover",
                        from_provider=target.name,
                        to_provider=nxt.name,
                        reason="resolution_failed",
                    )
                continue

            model = self._model_for(target, provider, req, primary=index == 0)
            key = (target.name, model)
            remaining = self._cooldown_remaining(key)
            if remaining > 0:
                failures.append(f"{self._label(target.name, model)}: cooldown active for {remaining:.0f}s")
                if index + 1 < len(self.targets):
                    nxt = self.targets[index + 1]
                    self._emit_failover(
                        target,
                        model,
                        nxt,
                        self._target_model_hint(nxt, req),
                        None,
                        cooldown_sec=remaining,
                    )
                continue

            retryable_failure: tuple[ErrorClassification, float] | None = None
            attempt = 0
            while True:
                attempt += 1
                attempt_req = req if model == str(req.model or "") else replace(req, model=model)
                try:
                    result = provider.complete(attempt_req)
                    self._clear_cooldown(key)
                    return result
                except Exception as exc:
                    info = classify_error(exc)
                    last_error = exc
                    if not info.retryable:
                        raise
                    if not self.enabled and info.retry_after is None:
                        raise
                    detail = _compact_detail(exc, info)
                    label = self._label(target.name, model)
                    status = f"HTTP {info.status}" if info.status is not None else info.reason
                    failures.append(f"{label}: {status}: {detail}")
                    cooldown = (
                        info.retry_after
                        if info.retry_after is not None and info.retry_after > 0
                        else self.cooldown_sec
                    )
                    self._set_cooldown(key, cooldown)
                    retryable_failure = (info, cooldown)

                    bounded_wait = info.retry_after is not None
                    has_fallback = index + 1 < len(self.targets)
                    if bounded_wait and not has_fallback and attempt < 2:
                        wait = min(float(info.retry_after or 0.0), self.max_retry_wait_sec)
                        self._emit(
                            "provider_retry_wait",
                            provider=target.name,
                            model=model,
                            wait_sec=round(wait, 3),
                            retry_after_sec=round(float(info.retry_after or 0.0), 3),
                            max_wait_sec=round(self.max_retry_wait_sec, 3),
                            status=info.status,
                            reason=info.reason,
                            attempt=attempt + 1,
                        )
                        self._status(f"provider {target.name} {info.reason}; retrying in {wait:.0f}s")
                        self.sleeper(wait)
                        continue

                    break

            if index + 1 < len(self.targets) and retryable_failure is not None:
                info, cooldown = retryable_failure
                nxt = self.targets[index + 1]
                self._emit_failover(
                    target,
                    model,
                    nxt,
                    self._target_model_hint(nxt, req),
                    info,
                    cooldown_sec=cooldown,
                )

        raise FailoverExhaustedError(failures or ["no provider attempt was made"]) from last_error


def clear_cooldowns() -> None:
    """Test hook: clear process-local provider cooldown state."""
    with _DEFAULT_LOCK:
        _DEFAULT_COOLDOWNS.clear()
