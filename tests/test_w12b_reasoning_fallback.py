import io
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import runner.providers as providers
from runner.loop import build_payload, main as loop_main
from runner.providers import CompletionRequest, OpenAICompatProvider


BASE_URL = "https://openrouter.test/api/v1"
MODEL = "z-ai/glm-5.3-flash"


class _FakeResponse:
    def __init__(self, text="ok"):
        self._buf = io.BytesIO(
            json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")
        )
        self.headers = {"Content-Type": "application/json"}

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _http_400(message: str) -> urllib.error.HTTPError:
    body = json.dumps({"error": {"message": message, "code": 400}}).encode("utf-8")
    return urllib.error.HTTPError(
        f"{BASE_URL}/chat/completions",
        400,
        "Bad Request",
        Message(),
        io.BytesIO(body),
    )


def _provider() -> OpenAICompatProvider:
    return OpenAICompatProvider(
        {
            "name": "openrouter.test",
            "url": BASE_URL,
            "model": MODEL,
            "key_env": "W12B_MISSING_KEY",
        }
    )


def _request() -> CompletionRequest:
    return CompletionRequest(
        messages=[{"role": "user", "content": "Hi"}],
        extra={"stream": False, "reasoning": {"enabled": False}},
    )


class TestReasoningMandatoryFallback(unittest.TestCase):
    def setUp(self):
        providers._REASONING_MANDATORY.clear()

    def tearDown(self):
        providers._REASONING_MANDATORY.clear()

    def test_mandatory_reasoning_400_retries_once_without_disable_and_caches(self):
        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode("utf-8")))
            if len(calls) == 1:
                raise _http_400("Reasoning is mandatory for this endpoint and cannot be disabled.")
            return _FakeResponse("ok")

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"AGENTS_HOST_DIR": tmp}, clear=False
        ), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = _provider().complete(_request())
            caps = json.loads((Path(tmp) / "cache" / "model_caps.json").read_text(encoding="utf-8"))

        self.assertEqual(result.text, "ok")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["reasoning"], {"enabled": False})
        self.assertNotIn("reasoning", calls[1])
        self.assertIn({"base_url": BASE_URL, "model": MODEL}, caps["reasoning_mandatory"])

    def test_reasoning_effort_none_retries_without_root_override(self):
        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode("utf-8")))
            if len(calls) == 1:
                raise _http_400("reasoning_effort is not supported by this endpoint")
            return _FakeResponse("effort-ok")

        req = CompletionRequest(
            messages=[{"role": "user", "content": "Hi"}],
            extra={"stream": False, "reasoning_effort": "none"},
        )
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"AGENTS_HOST_DIR": tmp}, clear=False
        ), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = _provider().complete(req)

        self.assertEqual(result.text, "effort-ok")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["reasoning_effort"], "none")
        self.assertNotIn("reasoning_effort", calls[1])

    def test_cached_mandatory_model_omits_disable_on_first_try(self):
        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode("utf-8")))
            return _FakeResponse("cached-ok")

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir()
            (cache_dir / "model_caps.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "reasoning_mandatory": [{"base_url": BASE_URL, "model": MODEL}],
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"AGENTS_HOST_DIR": tmp}, clear=False), patch(
                "urllib.request.urlopen", side_effect=fake_urlopen
            ):
                result = _provider().complete(_request())

        self.assertEqual(result.text, "cached-ok")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("reasoning", calls[0])

    def test_unrelated_http_400_does_not_blind_retry(self):
        for message in ("Invalid API key", "Maximum context length exceeded"):
            with self.subTest(message=message):
                calls = []

                def fake_urlopen(req, timeout=None):
                    calls.append(json.loads(req.data.decode("utf-8")))
                    raise _http_400(message)

                with tempfile.TemporaryDirectory() as tmp, patch.dict(
                    os.environ, {"AGENTS_HOST_DIR": tmp}, clear=False
                ), patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    with self.assertRaises(RuntimeError) as caught:
                        _provider().complete(_request())

                self.assertIn("chat completions HTTP 400", str(caught.exception))
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["reasoning"], {"enabled": False})


class TestFastTierTraceAssembly(unittest.TestCase):
    def test_fast_tier_forwards_include_prev_session_false_when_supported(self):
        import agents_traces.assemble as assemble_mod

        seen = {}

        def fake_assemble(
            session,
            *,
            store=None,
            limit=24,
            days=30,
            include_tools=False,
            include_prev_session=True,
        ):
            seen["include_prev_session"] = include_prev_session
            return []

        with patch.object(assemble_mod, "assemble_messages", fake_assemble), patch.dict(
            os.environ, {"AGENTS_HISTORY_TOOLS": "0"}, clear=False
        ):
            build_payload("ses_fast", "Hi", include_clock=False, turn_tier="fast")

        self.assertIs(seen["include_prev_session"], False)

    def test_fast_tier_skips_flag_for_legacy_assemble_signature(self):
        import agents_traces.assemble as assemble_mod

        seen = {"called": False}

        def fake_legacy_assemble(
            session,
            *,
            store=None,
            limit=24,
            days=30,
            include_tools=False,
        ):
            seen["called"] = True
            return []

        with patch.object(assemble_mod, "assemble_messages", fake_legacy_assemble), patch.dict(
            os.environ, {"AGENTS_HISTORY_TOOLS": "0"}, clear=False
        ):
            build_payload("ses_fast", "Hi", include_clock=False, turn_tier="fast")

        self.assertIs(seen["called"], True)

    def test_fast_turn_reuses_one_session_event_scan(self):
        from agents_traces.store import TraceStore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                "AGENTS_HOST_DIR": str(root / "host"),
                "AGENTS_IDENTITY_PATH": str(root / "identity.json"),
                "AGENTS_TRACES_DIR": str(root / "traces"),
                "AGENTS_NO_UPDATE_CHECK": "1",
                "AGENTS_PROJECT_CONTEXT": "0",
                "AGENTS_MEMORY_RULES": "0",
                "AGENTS_CORDIS_EXPOSE": "0",
                "AGENTS_WORKSPACE": "",
            }
            calls = []
            original = TraceStore.get_events_for_session

            def counting_get_events(store, session):
                calls.append(session)
                return original(store, session)

            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, env, clear=False), patch.object(
                TraceStore, "get_events_for_session", counting_get_events
            ), patch("runner.loop.openai_tools", return_value=[]), redirect_stdout(out), redirect_stderr(err):
                rc = loop_main(
                    [
                        "--channel",
                        "telegram",
                        "--user",
                        "w12b",
                        "--new-session",
                        "--message",
                        "hi",
                        "--assemble-only",
                    ]
                )

        self.assertEqual(rc, 0)
        # Brand-new empty fast session skips redundant full-directory trace scans completely.
        self.assertEqual(len(calls), 0)


if __name__ == "__main__":
    unittest.main()
