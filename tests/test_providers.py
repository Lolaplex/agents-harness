import io
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from runner.providers import (
    PROVIDERS_DIR,
    CompletionRequest,
    OpenAICompatProvider,
    _hoist_system,
    consume_sse,
    fetch_openai_compat_models,
    get_provider,
    list_providers,
    load_provider,
)


class TestConsumeSse(unittest.TestCase):
    def test_folds_content_deltas(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"sand"}}]}',
            'data: {"choices":[{"delta":{"content":"box-ok"}}]}',
            "data: [DONE]",
        ]
        text, tools, meta = consume_sse(lines)
        self.assertEqual(text, "sandbox-ok")
        self.assertIsNone(tools)
        self.assertEqual(meta["sse_chunks"], 2)

    def test_folds_tool_call_argument_pieces(self):
        lines = [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"search_memory","arguments":"{"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}',
            "data: [DONE]",
        ]
        text, tools, _ = consume_sse(lines)
        self.assertEqual(text, "")
        self.assertEqual(tools[0]["function"]["name"], "search_memory")
        self.assertEqual(tools[0]["function"]["arguments"], "{}")

    def test_folds_message_tool_calls(self):
        lines = [
            'data: {"choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"mcp_memory_search","arguments":"{\\"query\\":\\"canary\\"}"}}]}}]}',
            "data: [DONE]",
        ]
        text, tools, _ = consume_sse(lines)
        self.assertEqual(text, "")
        self.assertEqual(tools[0]["function"]["name"], "mcp_memory_search")
        self.assertIn("canary", tools[0]["function"]["arguments"])

    def test_preserves_thought_signature_extras(self):
        # Gemini attaches extra_content.google.thought_signature to streamed
        # functionCall parts; dropping it makes the follow-up request 400.
        lines = [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"list_catalog","arguments":"{}"},"extra_content":{"google":{"thought_signature":"sig-abc"}}}]}}]}',
            "data: [DONE]",
        ]
        text, tools, _ = consume_sse(lines)
        self.assertEqual(
            tools[0]["extra_content"]["google"]["thought_signature"], "sig-abc"
        )


class _FakeResponse:
    def __init__(self, body: bytes):
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Type": "application/json"}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestProviderKeyWarnings(unittest.TestCase):
    def test_warns_on_plaintext_api_key_and_preserves_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            manifest = {
                "name": "legacy.prov",
                "kind": "openai_compat",
                "when": "on_request",
                "cadence": "on_request",
                "verb": "chat.completions",
                "rests_on": "test",
                "expected_exit": 0,
                "url": "https://api.example/v1",
                "model": "gpt-test",
                "api_key": "sk-plaintext-legacy",
            }
            mpath = pdir / "legacy.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            with warnings.catch_warnings(record=True) as caught_load:
                warnings.simplefilter("always")
                loaded = load_provider(mpath)
            self.assertEqual(loaded["api_key"], "sk-plaintext-legacy")
            self.assertEqual(len(caught_load), 1)
            self.assertTrue(issubclass(caught_load[0].category, UserWarning))
            self.assertIn("api_key", str(caught_load[0].message))
            self.assertIn("key_env", str(caught_load[0].message))

            with warnings.catch_warnings(record=True) as caught_get:
                warnings.simplefilter("always")
                prov = get_provider("legacy.prov", providers_dir=pdir)
            self.assertEqual(len(caught_get), 1)

            seen_auth: list[str] = []

            def fake_urlopen(req, timeout=None):
                seen_auth.append(req.get_header("Authorization") or "")
                return _FakeResponse(
                    json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
                )

            with (
                patch.dict(os.environ, {"AGENTS_HOST_DIR": tmp, "LLM_API_KEY": ""}, clear=False),
                patch("urllib.request.urlopen", side_effect=fake_urlopen),
            ):
                res = prov.complete(
                    CompletionRequest(
                        messages=[{"role": "user", "content": "hi"}],
                        extra={"stream": False},
                    )
                )
            self.assertEqual(res.text, "ok")
            self.assertEqual(seen_auth, ["Bearer sk-plaintext-legacy"])

    def test_no_warning_for_key_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            manifest = {
                "name": "clean.prov",
                "kind": "openai_compat",
                "when": "on_request",
                "cadence": "on_request",
                "verb": "chat.completions",
                "rests_on": "test",
                "expected_exit": 0,
                "url": "https://api.example/v1",
                "model": "gpt-test",
                "key_env": "MY_PROVIDER_KEY",
            }
            mpath = pdir / "clean.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                load_provider(mpath)
                get_provider("clean.prov", providers_dir=pdir)
                OpenAICompatProvider({"name": "direct.clean", "key_env": "MY_KEY", "api_key": ""})
            self.assertEqual(caught, [])

    def test_direct_openaicompat_warns_on_plaintext_api_key(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            OpenAICompatProvider({"name": "direct.legacy", "api_key": "sk-direct"})
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, UserWarning))
        self.assertIn("api_key", str(caught[0].message))


def _http_error(code: int, retry_after: str | None = None):
    import email.message
    import urllib.error

    hdrs = email.message.Message()
    if retry_after is not None:
        hdrs["Retry-After"] = retry_after
    return urllib.error.HTTPError(
        "https://api.example/v1/chat/completions", code, "err", hdrs,
        io.BytesIO(b'{"error":"busy"}'))


class TestHoistSystem(unittest.TestCase):
    """Strict jinja templates (llama.cpp) reject any system entry that is
    not at index 0 — the loop appends clock/recall system blocks after
    assembled history, so the provider folds them into messages[0]."""

    def test_folds_trailing_systems_into_first(self):
        msgs = [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "system", "content": "<clock>t</clock>"},
            {"role": "system", "content": "recall"},
            {"role": "user", "content": "again"},
        ]
        out = _hoist_system(msgs)
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(out[0]["content"], "prompt\n\n<clock>t</clock>\n\nrecall")
        self.assertEqual([m["role"] for m in out],
                         ["system", "user", "assistant", "user"])

    def test_no_system_passthrough(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertIs(_hoist_system(msgs), msgs)

    def test_complete_posts_hoisted_messages(self):
        prov = OpenAICompatProvider(
            {"name": "p", "url": "https://api.example/v1", "model": "m",
             "key_env": "HOIST_TEST_KEY"}, _warn_plaintext=False)
        bodies = []

        def fake_urlopen(req, timeout=None):
            bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeResponse(json.dumps(
                {"choices": [{"message": {"content": "ok"}}]}).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            prov.complete(CompletionRequest(
                messages=[
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u1"},
                    {"role": "system", "content": "clock"},
                    {"role": "user", "content": "u2"},
                ],
                extra={"stream": False}))
        sent = bodies[0]["messages"]
        self.assertEqual([m["role"] for m in sent],
                         ["system", "user", "user"])
        # Trailing dynamic system blocks fold onto the following user message so
        # messages[0] stays static for LLM prompt prefix caching while still
        # avoiding mid-conversation system roles on strict jinja templates.
        self.assertEqual(sent[0]["content"], "s")
        self.assertEqual(sent[-1]["content"], "clock\n\nu2")


class TestProviderRetries(unittest.TestCase):
    def _prov(self, **extra):
        manifest = {"name": "retry.prov", "url": "https://api.example/v1",
                    "model": "m", "key_env": "RETRY_TEST_KEY"}
        manifest.update(extra)
        return OpenAICompatProvider(manifest)

    def _run(self, prov, outcomes):
        calls = []
        sleeps = []
        statuses = []

        def fake_urlopen(req, timeout=None):
            calls.append(json.loads(req.data.decode("utf-8")).get("model"))
            item = outcomes[len(calls) - 1]
            if isinstance(item, Exception):
                raise item
            return _FakeResponse(json.dumps(
                {"choices": [{"message": {"content": item}}]}).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                patch("runner.providers._sleep", side_effect=sleeps.append):
            try:
                res = prov.complete(CompletionRequest(
                    messages=[{"role": "user", "content": "hi"}],
                    extra={"stream": False}, on_status=statuses.append))
            except RuntimeError as exc:
                res = exc
        return res, calls, sleeps, statuses

    def test_retries_transient_then_succeeds(self):
        res, calls, sleeps, statuses = self._run(
            self._prov(), [_http_error(429), _http_error(503), "ok"])
        self.assertEqual(res.text, "ok")
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [1.0, 2.0])
        self.assertTrue(any("retry 1/2" in s for s in statuses))

    def test_gives_up_after_retries(self):
        res, calls, sleeps, _ = self._run(
            self._prov(), [_http_error(502) for _ in range(3)])
        self.assertIsInstance(res, RuntimeError)
        self.assertIn("HTTP 502", str(res))
        self.assertEqual(len(calls), 3)

    def test_non_transient_not_retried(self):
        res, calls, sleeps, _ = self._run(
            self._prov(), [_http_error(400), "never"])
        self.assertIsInstance(res, RuntimeError)
        self.assertIn("HTTP 400", str(res))
        self.assertEqual(len(calls), 1)
        self.assertEqual(sleeps, [])

    def test_retry_after_header_capped(self):
        res, calls, sleeps, _ = self._run(
            self._prov(), [_http_error(429, "3"), _http_error(429, "600"), "ok"])
        self.assertEqual(res.text, "ok")
        self.assertEqual(sleeps, [3.0, 10.0])

    def test_retry_after_http_date(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime

        future = format_datetime(
            datetime.now(timezone.utc) + timedelta(seconds=5), usegmt=True)
        past = format_datetime(
            datetime.now(timezone.utc) - timedelta(seconds=60), usegmt=True)
        far = format_datetime(
            datetime.now(timezone.utc) + timedelta(hours=1), usegmt=True)
        res, calls, sleeps, _ = self._run(
            self._prov(), [_http_error(503, future), _http_error(503, past),
                           "ok"])
        self.assertEqual(res.text, "ok")
        self.assertTrue(3.0 <= sleeps[0] <= 5.0, sleeps)
        self.assertEqual(sleeps[1], 0.0)
        res, _, sleeps, _ = self._run(
            self._prov(), [_http_error(429, far), "ok"])
        self.assertEqual(sleeps, [10.0])

    def test_retry_after_garbage_falls_back_to_backoff(self):
        res, _, sleeps, _ = self._run(
            self._prov(), [_http_error(429, "soon-ish"), "ok"])
        self.assertEqual(res.text, "ok")
        self.assertEqual(sleeps, [1.0])

    def test_manifest_retries_zero_disables(self):
        res, calls, _, _ = self._run(self._prov(retries=0), [_http_error(503), "x"])
        self.assertIsInstance(res, RuntimeError)
        self.assertEqual(len(calls), 1)


class TestFetchOpenAICompatModels(unittest.TestCase):
    def _fetch(self, body: bytes, manifest=None, env=None):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["method"] = req.get_method()
            seen["authorization"] = req.get_header("Authorization")
            seen["headers"] = {k.lower(): v for k, v in req.header_items()}
            seen["timeout"] = timeout
            return _FakeResponse(body)

        merged_env = {"AGENTS_SECRETS_ORDER": "env-first"}
        merged_env.update(env or {})
        with patch.dict(os.environ, merged_env, clear=False), \
                patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = fetch_openai_compat_models(
                manifest or {"name": "models.prov", "url": "https://api.example/v1"},
                timeout=3,
            )
        return result, seen

    def test_strips_chat_completions_and_sends_bearer(self):
        body = json.dumps({"data": [{"id": "model-a"}]}).encode("utf-8")
        result, seen = self._fetch(
            body,
            {
                "name": "models.prov",
                "url": "https://api.example/v1/chat/completions",
                "key_env": "W25_MODELS_KEY",
            },
            {"W25_MODELS_KEY": "w25-secret"},
        )
        self.assertEqual(result, ["model-a"])
        self.assertEqual(seen["url"], "https://api.example/v1/models")
        self.assertEqual(seen["method"], "GET")
        self.assertEqual(seen["authorization"], "Bearer w25-secret")
        self.assertEqual(seen["timeout"], 3)

    def test_url_env_overrides_manifest_url(self):
        body = json.dumps({"data": [{"id": "model-a"}]}).encode("utf-8")
        result, seen = self._fetch(
            body,
            {
                "name": "models.prov",
                "url": "https://manifest.example/v1",
                "url_env": "W25_MODELS_URL",
                "key_env": "W25_MODELS_KEY",
            },
            {"W25_MODELS_URL": "https://override.example/v1/"},
        )
        self.assertEqual(result, ["model-a"])
        self.assertEqual(seen["url"], "https://override.example/v1/models")

    def test_generic_llm_key_fallback_when_manifest_has_no_key_env(self):
        body = json.dumps({"data": [{"id": "model-a"}]}).encode("utf-8")
        _, seen = self._fetch(body, env={"LLM_API_KEY": "generic-secret"})
        self.assertEqual(seen["authorization"], "Bearer generic-secret")

    def test_dedupe_preserves_endpoint_order(self):
        body = json.dumps({"data": [
            {"id": "alpha"}, {"id": "beta"}, {"id": "alpha"},
            {"id": "gamma"}, {"id": "beta"},
        ]}).encode("utf-8")
        result, _ = self._fetch(body)
        self.assertEqual(result, ["alpha", "beta", "gamma"])

    def test_model_count_cap(self):
        body = json.dumps({
            "data": [{"id": f"model-{i}"} for i in range(1005)]
        }).encode("utf-8")
        result, _ = self._fetch(body)
        self.assertEqual(len(result), 1000)
        self.assertEqual(result[0], "model-0")
        self.assertEqual(result[-1], "model-999")

    def test_response_size_cap(self):
        body = b"x" * (4 * 1024 * 1024 + 1)
        with patch.dict(os.environ, {"AGENTS_SECRETS_ORDER": "env-first"}, clear=False), \
                patch("urllib.request.urlopen", return_value=_FakeResponse(body)):
            with self.assertRaisesRegex(RuntimeError, "4 MiB"):
                fetch_openai_compat_models({"url": "https://api.example/v1"})

    def test_rejects_non_openai_shapes(self):
        payloads = [
            {},
            [],
            {"models": [{"id": "model-a"}]},
            {"data": {}},
            {"data": ["model-a"]},
            {"data": [{"name": "model-a"}]},
            {"data": [{"id": 7}]},
        ]
        for payload in payloads:
            with self.subTest(payload=payload), \
                    patch.dict(os.environ, {"AGENTS_SECRETS_ORDER": "env-first"}, clear=False), \
                    patch("urllib.request.urlopen", return_value=_FakeResponse(json.dumps(payload).encode("utf-8"))):
                with self.assertRaisesRegex(RuntimeError, "OpenAI shape"):
                    fetch_openai_compat_models({"url": "https://api.example/v1"})

    def test_invalid_json_fails_loud(self):
        with patch.dict(os.environ, {"AGENTS_SECRETS_ORDER": "env-first"}, clear=False), \
                patch("urllib.request.urlopen", return_value=_FakeResponse(b"not-json")):
            with self.assertRaisesRegex(RuntimeError, "valid JSON"):
                fetch_openai_compat_models({"url": "https://api.example/v1"})

    def test_errors_do_not_leak_secret(self):
        import email.message
        import urllib.error

        secret = "w25-secret-do-not-leak"
        hdrs = email.message.Message()
        err = urllib.error.HTTPError(
            "https://api.example/v1/models", 500, "err", hdrs,
            io.BytesIO(json.dumps({"error": secret}).encode("utf-8")))
        env = {"AGENTS_SECRETS_ORDER": "env-first", "W25_MODELS_KEY": secret}
        manifest = {
            "url": "https://api.example/v1",
            "key_env": "W25_MODELS_KEY",
        }
        with patch.dict(os.environ, env, clear=False), \
                patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(RuntimeError) as caught:
                fetch_openai_compat_models(manifest)
        self.assertNotIn(secret, str(caught.exception))
        self.assertNotIn(secret, str(caught.exception.__cause__))

        with patch.dict(os.environ, env, clear=False), \
                patch("urllib.request.urlopen", return_value=_FakeResponse(secret.encode("utf-8"))):
            with self.assertRaises(RuntimeError) as caught:
                fetch_openai_compat_models(manifest)
        self.assertNotIn(secret, str(caught.exception))

    def test_forwards_manifest_headers_without_overriding_auth(self):
        body = json.dumps({"data": [{"id": "claude-sonnet-4-20250514"}]}).encode("utf-8")
        result, seen = self._fetch(
            body,
            {
                "name": "anthropic",
                "url": "https://api.anthropic.com/v1",
                "key_env": "ANTHROPIC_API_KEY",
                "headers": {
                    "anthropic-version": "2023-06-01",
                    "Authorization": "Bearer spoofed",
                },
            },
            {"ANTHROPIC_API_KEY": "sk-ant-real"},
        )
        self.assertEqual(result, ["claude-sonnet-4-20250514"])
        self.assertEqual(seen["headers"].get("anthropic-version"), "2023-06-01")
        self.assertEqual(seen["authorization"], "Bearer sk-ant-real")


class TestFirstClassProviderManifests(unittest.TestCase):
    def test_registry_manifests_load_and_preserve_schema_fields(self):
        rows = list_providers(PROVIDERS_DIR)
        by_name = {str(row["name"]): row for row in rows}
        expected = {
            "anthropic": (
                "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY", True,
                "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL", "Anthropic"),
            "openrouter": (
                "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", True,
                "OPENROUTER_BASE_URL", "OPENROUTER_MODEL", "OpenRouter"),
            "openai": (
                "https://api.openai.com/v1", "OPENAI_API_KEY", True,
                "OPENAI_BASE_URL", "OPENAI_MODEL", "OpenAI"),
            "gemini": (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "GEMINI_API_KEY", True, "GEMINI_BASE_URL", "GEMINI_MODEL",
                "Google Gemini"),
            "lmstudio": (
                "http://127.0.0.1:1234/v1", "LMSTUDIO_API_KEY", False,
                "LMSTUDIO_BASE_URL", "LMSTUDIO_MODEL", "LM Studio"),
            "ollama": (
                "http://127.0.0.1:11434/v1", "OLLAMA_API_KEY", False,
                "OLLAMA_BASE_URL", "OLLAMA_MODEL", "Ollama"),
        }
        for name, (url, key_env, key_required, url_env, model_env, label) in expected.items():
            with self.subTest(name=name):
                self.assertIn(name, by_name)
                row = by_name[name]
                self.assertEqual(row["kind"], "openai_compat")
                self.assertEqual(row["verb"], "chat.completions")
                self.assertEqual(row["url"], url)
                self.assertEqual(row["key_env"], key_env)
                self.assertEqual(row["key_required"], key_required)
                self.assertEqual(row["url_env"], url_env)
                self.assertEqual(row["model_env"], model_env)
                self.assertEqual(row["label"], label)
                self.assertIs(row["auto_discover"], True)
                self.assertEqual(row["first_byte_sec"], 180 if name == "gemini" else 90)
                self.assertEqual(row["idle_sec"], 120 if name == "gemini" else 20)
        self.assertEqual(
            by_name["anthropic"].get("headers"),
            {"anthropic-version": "2023-06-01"},
        )

    def test_openai_default_legacy_env_shim_unchanged(self):
        rows = list_providers(PROVIDERS_DIR)
        legacy = next(row for row in rows if row["name"] == "openai.default")
        self.assertEqual(legacy["url_env"], "LLM_BASE_URL")
        self.assertEqual(legacy["key_env"], "LLM_API_KEY")
        self.assertEqual(legacy["model_env"], "LLM_MODEL")
        self.assertNotIn("url", legacy)
        self.assertNotIn("auto_discover", legacy)
        self.assertNotIn("key_required", legacy)


if __name__ == "__main__":
    unittest.main()


class TestWorkspaceProviderOverlays(unittest.TestCase):
    """agents-harness#37: <host>/providers/ws-<id> layering."""

    def test_ws_overlay_overrides_host(self):
        import json
        import os
        from unittest.mock import patch
        from agents_workspace import Host
        from runner.providers import find_provider

        with tempfile.TemporaryDirectory() as tmp:
            host = Host.open(tmp)
            host.create("ws-a")
            host.create("ws-b")
            (host.dir / "providers").mkdir(parents=True)
            (host.dir / "providers" / "custom.json").write_text(json.dumps(
                {"name": "custom", "kind": "echo", "verb": "true", "cadence": "on_request", "rests_on": []}), encoding="utf-8")
            ws_dir = host.dir / "providers" / "ws-ws-a"
            ws_dir.mkdir(parents=True)
            (ws_dir / "custom.json").write_text(json.dumps(
                {"name": "custom", "kind": "scripted", "verb": "true", "cadence": "on_request", "rests_on": [], "tool_name": "ws-a-tool"}), encoding="utf-8")
            env = {"AGENTS_HOST_DIR": tmp, "AGENTS_WORKSPACE": "ws-a"}
            with patch.dict(os.environ, env, clear=False):
                row = find_provider("custom")
                self.assertEqual(row["kind"], "scripted")
            env = {"AGENTS_HOST_DIR": tmp, "AGENTS_WORKSPACE": "ws-b"}
            with patch.dict(os.environ, env, clear=False):
                row = find_provider("custom")
                self.assertEqual(row["kind"], "echo")

    def test_ws_local_providers_dir_ignored(self):
        import json
        import os
        from unittest.mock import patch
        from agents_workspace import Host
        from runner.providers import find_provider

        with tempfile.TemporaryDirectory() as tmp:
            host = Host.open(tmp)
            ws = host.create("ws-a")
            poison = ws.dir / "providers"
            poison.mkdir(parents=True)
            (poison / "evil.json").write_text(json.dumps(
                {"name": "evil", "kind": "echo", "verb": "true", "cadence": "on_request", "rests_on": []}), encoding="utf-8")
            env = {"AGENTS_HOST_DIR": tmp, "AGENTS_WORKSPACE": "ws-a"}
            with patch.dict(os.environ, env, clear=False):
                self.assertIsNone(find_provider("evil"))
