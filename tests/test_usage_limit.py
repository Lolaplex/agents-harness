"""A used-up quota is told apart from other failures, with its end if known."""

from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message

import pytest

from runner import loop
from runner.failover import FailoverPolicy, usage_limit
from runner.providers import CompletionRequest

NOW = 1_800_000_000.0


def _http(code, body="", **headers):
    msg = Message()
    for key, value in headers.items():
        msg[key.replace("_", "-")] = value
    cause = urllib.error.HTTPError("https://x", code, "no", msg, io.BytesIO(b""))
    err = RuntimeError(f"chat completions HTTP {code}: {body}")
    err.__cause__ = cause
    return err


@pytest.mark.parametrize("exc, expected", [
    (_http(429, Retry_After="90"), NOW + 90),
    (_http(429, X_RateLimit_Reset=str(int((NOW + 60) * 1000))), NOW + 60),
    (_http(429, X_RateLimit_Reset=str(int(NOW + 60))), NOW + 60),
    (_http(429, '{"details": [{"retryDelay": "34s"}]}'), NOW + 34),
    (_http(429), 0),
    (_http(402, "insufficient credits"), 0),
    (_http(401, "bad key"), None),
    (_http(500, "oops"), None),
    (RuntimeError("LLM idle/first-byte timeout"), None),
])
def test_limits_and_other_failures(exc, expected):
    assert usage_limit(exc, now=NOW) == expected


def test_the_end_survives_the_failover_and_reaches_the_chat(capsys):
    class Used:
        name = "used"

        def complete(self, req):
            raise _http(429, Retry_After="3600")

    policy = FailoverPolicy(Used(), fallbacks=[], sleeper=lambda _s: None, cooldowns={})
    for _ in range(2):  # the second time only the cooldown is left
        with pytest.raises(Exception) as caught:
            policy.complete(CompletionRequest(messages=[], model="m"))
        assert 3590 <= usage_limit(caught.value, now=NOW) - NOW <= 3600
    assert loop._failure_text(caught.value, 'HTTP 429: {"error": {"message": "used up"}}; again', "half") == "half"
    event = json.loads(capsys.readouterr().err.splitlines()[-1].partition(" ")[2])
    assert (event["type"], event["text"], event["resets_at"] > 0) == ("usage_limit", "used up", True)
    assert loop._failure_text(RuntimeError("boom"), "boom") == "Turn failed: boom"
