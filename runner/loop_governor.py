"""Adaptive tool-loop governor.

Pure round accounting for ``runner.loop``: progress signatures, stall nudges,
explicit caps, and the emergency circuit breaker. No provider or tool imports.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

GovernorAction = Literal["continue", "nudge", "stop_stall", "stop_cap"]


@dataclass
class RoundDecision:
    action: GovernorAction
    nudge_message: str | None = None
    stop_reason: str | None = None
    checkpoint: dict[str, Any] | None = None
    budget_hint: str = ""


@dataclass
class LoopGovernor:
    mode: str = "auto"
    explicit_max_rounds: int | None = None
    unbounded: bool = False
    quantum: int | None = None
    max_stall_nudge: int = 2
    max_stall_stop: int = 4
    max_consecutive_errors: int = 6
    emergency_cap: int = 500
    rounds_completed: int = field(default=0, init=False)
    quantum_index: int = field(default=0, init=False)
    stall_score: int = field(default=0, init=False)
    consecutive_error_rounds: int = field(default=0, init=False)
    progress_rounds: int = field(default=0, init=False)
    last_signature: str = field(default="", init=False)
    _invocations: set[str] = field(default_factory=set, init=False, repr=False)
    _observation_window: list[set[str]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.mode = (self.mode or "auto").strip().lower()
        if self.mode not in {"fast", "auto", "agent", "deep"}:
            raise ValueError("mode must be one of: fast, auto, agent, deep")
        if self.quantum is None:
            self.quantum = {"fast": 15, "auto": 30, "agent": 30, "deep": 60}[self.mode]
        self.quantum = max(1, int(self.quantum))
        self.max_stall_nudge = max(1, int(self.max_stall_nudge))
        self.max_stall_stop = max(1, int(self.max_stall_stop))
        self.max_consecutive_errors = max(1, int(self.max_consecutive_errors))
        self.emergency_cap = max(1, int(self.emergency_cap))
        if self.explicit_max_rounds is not None:
            self.explicit_max_rounds = max(1, int(self.explicit_max_rounds))

    @property
    def hard_cap(self) -> int:
        if self.explicit_max_rounds is not None:
            return self.explicit_max_rounds
        return self.emergency_cap

    def record_round(
        self,
        calls: list[dict[str, Any]],
        tool_msgs: list[dict[str, Any]],
        *,
        new_receipts: int = 0,
    ) -> RoundDecision:
        """Record one executed tool round and decide how the loop continues."""
        self.rounds_completed += 1
        entries = self._entries(calls, tool_msgs)
        status_rows = getattr(tool_msgs, "round_status", None)
        if not isinstance(status_rows, list):
            status_rows = []

        prior_invocations = set(self._invocations)
        prior_observations: set[str] = set()
        for round_observations in self._observation_window[-6:]:
            prior_observations.update(round_observations)

        round_parts: list[str] = []
        round_observations: set[str] = set()
        seen_this_round: set[str] = set()
        unproductive: list[bool] = []
        errors: list[bool] = []
        new_observations: list[bool] = []

        for index, entry in enumerate(entries):
            name, args_norm, content_norm, invocation_key, observation_key = entry
            round_parts.append(self._digest((name, args_norm, content_norm)))
            round_observations.add(observation_key)

            status = status_rows[index] if index < len(status_rows) and isinstance(status_rows[index], dict) else {}
            is_error = self._is_error(content_norm, status)
            cache_hit = bool(status.get("cache_hit")) or "was already called with identical arguments" in content_norm.lower()
            repeated_call = invocation_key in prior_invocations or invocation_key in seen_this_round or cache_hit
            repeated_observation = observation_key in prior_observations
            seen_this_round.add(invocation_key)

            errors.append(is_error)
            new_observations.append(not repeated_observation)
            unproductive.append(is_error or cache_hit or repeated_call or repeated_observation)
            self._invocations.add(invocation_key)

        self._observation_window.append(round_observations)
        self._observation_window = self._observation_window[-6:]
        self.last_signature = self._digest(round_parts)

        all_errors = bool(entries) and all(errors)
        error_probe_progress = all_errors and bool(new_observations) and any(new_observations)
        all_unproductive = bool(entries) and all(unproductive)
        productive = bool(entries) and (new_receipts > 0 or not all_unproductive)
        if productive:
            self.stall_score = 0
            self.consecutive_error_rounds = 0
            self.progress_rounds += 1
        else:
            self.stall_score += 1
            if all_errors:
                self.consecutive_error_rounds += 1
            else:
                self.consecutive_error_rounds = 0

        self.quantum_index = self.rounds_completed // int(self.quantum or 1)
        action: GovernorAction = "continue"
        nudge_message: str | None = None
        stop_reason: str | None = None

        if self.rounds_completed >= self.hard_cap:
            action = "stop_cap"
            if self.explicit_max_rounds is not None:
                stop_reason = f"explicit max tool rounds reached ({self.hard_cap})"
            elif self.unbounded:
                stop_reason = f"unbounded emergency tool round cap reached ({self.hard_cap})"
            else:
                stop_reason = f"emergency tool round cap reached ({self.hard_cap})"
        elif self.consecutive_error_rounds >= self.max_consecutive_errors:
            action = "stop_stall"
            stop_reason = (
                "tool error circuit breaker: "
                f"{self.consecutive_error_rounds} consecutive error rounds"
            )
        elif self.stall_score >= self.max_stall_stop and not error_probe_progress:
            action = "stop_stall"
            stop_reason = f"tool loop stalled: {self.stall_score} consecutive rounds without progress"
        elif self.stall_score == self.max_stall_nudge:
            action = "nudge"
            nudge_message = (
                "Tool rounds are repeating without progress. Change strategy: use different "
                "tools or arguments, gather missing information, or wrap up with what is known. "
                "Do not repeat the same call."
            )

        checkpoint: dict[str, Any] | None = None
        if action in ("continue", "nudge") and self.rounds_completed % int(self.quantum or 1) == 0:
            checkpoint = {
                "round": self.rounds_completed,
                "quantum": self.quantum_index,
                "stall_score": self.stall_score,
                "progress_rounds": self.progress_rounds,
                "status": "extending",
            }

        return RoundDecision(
            action=action,
            nudge_message=nudge_message,
            stop_reason=stop_reason,
            checkpoint=checkpoint,
            budget_hint=self._budget_hint(),
        )

    def _budget_hint(self) -> str:
        return f"[governor: round={self.rounds_completed}, stall={self.stall_score}, mode={self.mode}]"

    def _entries(
        self,
        calls: list[dict[str, Any]],
        tool_msgs: list[dict[str, Any]],
    ) -> list[tuple[str, str, str, str, str]]:
        contents: list[str] = []
        for msg in tool_msgs or []:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "tool")
            if role == "tool":
                contents.append("" if msg.get("content") is None else str(msg.get("content")))

        entries: list[tuple[str, str, str, str, str]] = []
        for index, call in enumerate(calls or []):
            name, args_norm = self._call_parts(call)
            content = contents[index] if index < len(contents) else ""
            content_norm = self._normalize_text(content)
            invocation_key = self._digest((name, args_norm))
            observation_key = self._digest((name, content_norm))
            entries.append((name, args_norm, content_norm, invocation_key, observation_key))
        return entries

    def _call_parts(self, call: dict[str, Any]) -> tuple[str, str]:
        if not isinstance(call, dict):
            return "", ""
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = str(fn.get("name") or call.get("name") or "").strip()
        raw_args = fn.get("arguments")
        if raw_args is None:
            raw_args = call.get("arguments") or {}
        if isinstance(raw_args, str):
            text = raw_args.strip()
            if text:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = text
            else:
                parsed = {}
        else:
            parsed = raw_args
        return name, self._canonical_json(self._normalize_value(parsed))

    @classmethod
    def _normalize_value(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): cls._normalize_value(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._normalize_value(item) for item in value]
        return value

    @staticmethod
    def _normalize_text(value: Any) -> str:
        return " ".join(("" if value is None else str(value)).split())

    @staticmethod
    def _canonical_json(value: Any) -> str:
        try:
            return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            return str(value)

    @classmethod
    def _digest(cls, value: Any) -> str:
        blob = cls._canonical_json(value)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _is_error(content: str, status: dict[str, Any]) -> bool:
        if "ok" in status:
            return not bool(status.get("ok"))
        text = (content or "").strip().lower()
        surfaces = [text]
        if text.startswith("<untrusted_data"):
            end = text.find(">")
            if end >= 0:
                surfaces.append(text[end + 1 :].strip())
        prefixes = (
            "error:",
            "error ",
            "[error",
            "refused:",
            "denied:",
            "timeout",
            "failed",
            "failure:",
            "fatal:",
            "traceback",
            "unknown tool",
            "unknown module",
            "unknown cordis tool",
            "exception",
        )
        return any(surface.startswith(prefixes) for surface in surfaces for prefix in prefixes)
