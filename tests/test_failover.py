import email.message
import io
import os
import unittest
import urllib.error
from unittest.mock import patch

from runner.failover import FailoverExhaustedError, FailoverPolicy, _DEFAULT_COOLDOWNS
from runner.providers import CompletionRequest, CompletionResult


def _http_error(code: int, retry_after: str | None = None, body: bytes = b'{"error":"busy"}'):
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(
        "https://api.example/v1/chat/completions",
        code,
        "err",
        headers,
        io.BytesIO(body),
    )


class SequenceProvider:
    def __init__(self, name: str, outcomes, model: str = ""):
        self.name = name
        self.manifest = {"model": model} if model else {}
        self.outcomes = list(outcomes)
        self.requests = []

    def complete(self, req):
        self.requests.append(req)
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return CompletionResult(text=str(item))


def _request(model: str = "primary-model") -> CompletionRequest:
    return CompletionRequest(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        extra={"stream": False},
    )


class TestFailoverPolicy(unittest.TestCase):
    def test_retry_after_waits_and_succeeds_on_retry(self):
        primary = SequenceProvider("primary", [_http_error(429, "2"), "ok"])
        sleeps = []
        events = []
        policy = FailoverPolicy(
            primary,
            fallbacks=[],
            sleeper=sleeps.append,
            event_sink=lambda event_type, **fields: events.append((event_type, fields)),
            cooldowns={},
            clock=lambda: 100.0,
        )

        result = policy.complete(_request())

        self.assertEqual(result.text, "ok")
        self.assertEqual(len(primary.requests), 2)
        self.assertEqual(sleeps, [2.0])
        wait_events = [fields for event, fields in events if event == "provider_retry_wait"]
        self.assertEqual(len(wait_events), 1)
        self.assertEqual(wait_events[0]["provider"], "primary")
        self.assertEqual(wait_events[0]["wait_sec"], 2.0)

    def test_retry_wait_is_capped_by_max_retry_wait(self):
        primary = SequenceProvider("primary", [_http_error(429, "120"), "ok"])
        sleeps = []
        events = []
        policy = FailoverPolicy(
            primary,
            fallbacks=[],
            max_retry_wait_sec=60,
            sleeper=sleeps.append,
            event_sink=lambda event_type, **fields: events.append((event_type, fields)),
            cooldowns={},
            clock=lambda: 100.0,
        )

        result = policy.complete(_request())

        self.assertEqual(result.text, "ok")
        self.assertEqual(sleeps, [60.0])
        wait_event = [fields for event, fields in events if event == "provider_retry_wait"][0]
        self.assertEqual(wait_event["wait_sec"], 60.0)
        self.assertEqual(wait_event["retry_after_sec"], 120.0)

    def test_quota_error_fails_over_sets_cooldown_and_emits_event(self):
        primary = SequenceProvider("primary", [_http_error(429, "30")])
        secondary = SequenceProvider("secondary", ["backup-ok"])
        sleeps = []
        events = []
        cooldowns = {}
        policy = FailoverPolicy(
            primary,
            fallbacks=[(secondary, "backup-model")],
            sleeper=sleeps.append,
            event_sink=lambda event_type, **fields: events.append((event_type, fields)),
            cooldowns=cooldowns,
            clock=lambda: 100.0,
        )

        result = policy.complete(_request())

        self.assertEqual(result.text, "backup-ok")
        self.assertEqual(len(primary.requests), 1)
        self.assertEqual(len(secondary.requests), 1)
        self.assertEqual(secondary.requests[0].model, "backup-model")
        self.assertEqual(sleeps, [])
        self.assertEqual(cooldowns[("primary", "primary-model")], 130.0)
        failover_events = [fields for event, fields in events if event == "provider_failover"]
        self.assertEqual(len(failover_events), 1)
        self.assertEqual(failover_events[0]["from_provider"], "primary")
        self.assertEqual(failover_events[0]["to_provider"], "secondary")
        self.assertEqual(failover_events[0]["reason"], "rate_limit")

    def test_fallback_without_model_uses_fallback_profile_default(self):
        primary = SequenceProvider("primary", [_http_error(429)])
        secondary = SequenceProvider("secondary", ["backup-ok"], model="secondary-default")
        policy = FailoverPolicy(
            primary,
            fallbacks=[secondary],
            cooldowns={},
            clock=lambda: 100.0,
        )

        result = policy.complete(_request())

        self.assertEqual(result.text, "backup-ok")
        self.assertEqual(secondary.requests[0].model, "secondary-default")
        self.assertNotEqual(secondary.requests[0].model, "primary-model")

    def test_loop_complete_once_resolves_env_fallback_and_emits_sideband(self):
        from runner.loop import _complete_once

        _DEFAULT_COOLDOWNS.clear()
        primary = SequenceProvider("primary", [_http_error(429)])
        secondary = SequenceProvider("backup", ["backup-ok"])
        env = {"AGENTS_FALLBACK_PROVIDERS": "backup:backup-model"}
        with patch.dict(os.environ, env, clear=False), \
                patch("runner.loop.get_provider", return_value=secondary) as factory, \
                patch("runner.loop.emit_sideband") as sideband:
            result = _complete_once(primary, _request(), session="ses_failover")

        self.assertEqual(result.text, "backup-ok")
        factory.assert_called_once_with("backup")
        self.assertEqual(secondary.requests[0].model, "backup-model")
        event_types = [call.args[0] for call in sideband.call_args_list]
        self.assertIn("provider_failover", event_types)
        failover_call = next(call for call in sideband.call_args_list if call.args[0] == "provider_failover")
        self.assertEqual(failover_call.kwargs["from_provider"], "primary")
        self.assertEqual(failover_call.kwargs["to_provider"], "backup")
        self.assertEqual(failover_call.kwargs["session"], "ses_failover")

    def test_non_retryable_401_400_fail_loud_without_wait_or_failover(self):
        for code in (401, 400):
            with self.subTest(code=code):
                err = _http_error(code)
                primary = SequenceProvider("primary", [err])
                secondary = SequenceProvider("secondary", ["never"])
                sleeps = []
                events = []
                policy = FailoverPolicy(
                    primary,
                    fallbacks=[secondary],
                    sleeper=sleeps.append,
                    event_sink=lambda event_type, **fields: events.append((event_type, fields)),
                    cooldowns={},
                    clock=lambda: 100.0,
                )

                with self.assertRaises(urllib.error.HTTPError) as caught:
                    policy.complete(_request())

                self.assertIs(caught.exception, err)
                self.assertEqual(len(primary.requests), 1)
                self.assertEqual(len(secondary.requests), 0)
                self.assertEqual(sleeps, [])
                self.assertEqual(events, [])

    def test_all_providers_exhausted_fails_loud_with_aggregate_error(self):
        primary = SequenceProvider("primary", [_http_error(429)])
        secondary = SequenceProvider("secondary", [_http_error(503)])
        sleeps = []
        policy = FailoverPolicy(
            primary,
            fallbacks=[(secondary, "backup-model")],
            sleeper=sleeps.append,
            cooldowns={},
            clock=lambda: 100.0,
        )

        with self.assertRaises(FailoverExhaustedError) as caught:
            policy.complete(_request())

        message = str(caught.exception)
        self.assertIn("all providers exhausted", message)
        self.assertIn("primary[primary-model]", message)
        self.assertIn("HTTP 429", message)
        self.assertIn("secondary[backup-model]", message)
        self.assertIn("HTTP 503", message)
        self.assertEqual(sleeps, [])


if __name__ == "__main__":
    unittest.main()
