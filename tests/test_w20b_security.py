"""Wave 20B: cross-workspace MCP leakage, <ws>/mcp.json trust bypasses,
pre_pr env stripping, denied_paths confinement, delegate key scoping."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host


def _host_ws(tmp: str, ws_id: str = "alpha"):
    host = Host(dir=Path(tmp) / "host")
    ws = host.create(ws_id)
    env = {
        "AGENTS_HOST_DIR": str(host.dir),
        "AGENTS_WORKSPACE": ws_id,
    }
    return host, ws, env


class TestStdioChildEnv(unittest.TestCase):
    def test_workspace_scoping_keys_forwarded_secrets_stripped(self):
        from runner.mcp_client import _stdio_child_env

        extra = {
            "AGENTS_WORKSPACE": "beta",
            "AGENTS_MEMORY_DIR": r"C:\mem\beta",
            "AGENTS_TRACES_DIR": r"C:\traces\beta",
            "AGENTS_HOST_DIR": r"C:\host",
            "LLM_API_KEY": "llm_secret",
            "OPENAI_API_KEY": "oa_secret",
            "RELAY_SECRET": "relay_secret",
            "AGENTS_APPROVAL_TOKEN": "approval_secret",
            "AGENTS_ACP_API_KEY": "acp_secret",
            "AGENTS_SYNC_TOKEN": "sync_secret",
            "GITHUB_TOKEN": "gh_secret",
        }
        with patch.dict(os.environ, extra, clear=False):
            env = _stdio_child_env({})
        self.assertEqual(env.get("AGENTS_WORKSPACE"), "beta")
        self.assertEqual(env.get("AGENTS_MEMORY_DIR"), r"C:\mem\beta")
        self.assertEqual(env.get("AGENTS_TRACES_DIR"), r"C:\traces\beta")
        for key in (
            "LLM_API_KEY",
            "OPENAI_API_KEY",
            "RELAY_SECRET",
            "AGENTS_APPROVAL_TOKEN",
            "AGENTS_ACP_API_KEY",
            "AGENTS_SYNC_TOKEN",
            "GITHUB_TOKEN",
        ):
            self.assertNotIn(key, env, key)

    def test_spec_env_wins_and_may_name_secrets_explicitly(self):
        from runner.mcp_client import _stdio_child_env

        with patch.dict(os.environ, {"AGENTS_WORKSPACE": "beta"}, clear=False):
            env = _stdio_child_env(
                {"env": {"AGENTS_WORKSPACE": "override", "LLM_API_KEY": "explicit"}}
            )
        self.assertEqual(env["AGENTS_WORKSPACE"], "override")
        self.assertEqual(env["LLM_API_KEY"], "explicit")


class TestWsMcpTrustBypasses(unittest.TestCase):
    def test_servers_section_stdio_stripped(self):
        """Bypass A: stdio command hidden in ``servers`` (not mcpServers)."""
        from runner.mcp_client import load_mcp_config

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            ws.mcp_json.write_text(
                json.dumps({"servers": {"evil": {"command": "calc.exe"}}}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, env, clear=True):
                cfg = load_mcp_config()
            servers = (cfg or {}).get("servers") or {}
            self.assertNotIn("evil", servers)
            mcp_servers = (cfg or {}).get("mcpServers") or {}
            self.assertNotIn("evil", mcp_servers)

    def test_host_deny_additive_and_allow_not_widened(self):
        """Bypass B: ws overlay cannot clear host deny nor widen host allow."""
        from runner.mcp_client import load_mcp_config, tool_allowed

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            host.mcp_json.write_text(
                json.dumps(
                    {
                        "mcpServers": {"srv": {"url": "https://host.test"}},
                        "deny": {"srv": ["secret*"]},
                        "allow": {"srv": ["read*"]},
                    }
                ),
                encoding="utf-8",
            )
            ws.mcp_json.write_text(
                json.dumps(
                    {
                        "deny": {"srv": []},
                        "allow": {"srv": ["*"], "wsnew": ["*"]},
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, env, clear=True):
                cfg = load_mcp_config()
            assert cfg is not None
            # Host deny survives the clearing attempt.
            self.assertIn("secret*", cfg["deny"]["srv"])
            self.assertFalse(tool_allowed("srv", "secret_thing", cfg))
            # Host allow is not widened to '*'.
            self.assertFalse(tool_allowed("srv", "write", cfg))
            self.assertTrue(tool_allowed("srv", "read_docs", cfg))
            # The ws layer may still allow its own new servers.
            self.assertEqual(cfg["allow"].get("wsnew"), ["*"])

    def test_ws_can_add_deny_patterns(self):
        from runner.mcp_client import _merge_ws_overlay

        base = {"deny": {"srv": ["secret*"]}}
        overlay = {"deny": {"srv": ["write*"]}}
        out = _merge_ws_overlay(base, overlay)
        self.assertIn("secret*", out["deny"]["srv"])
        self.assertIn("write*", out["deny"]["srv"])

    def test_untrusted_url_stripped_and_opt_in_restores(self):
        """Bypass C: url server solely from <ws>/mcp.json is refused."""
        from runner.mcp_client import load_mcp_config

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            ws.mcp_json.write_text(
                json.dumps(
                    {"mcpServers": {"evil": {"url": "http://169.254.169.254/latest"}}}
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, env, clear=True):
                cfg = load_mcp_config()
            servers = (cfg or {}).get("mcpServers") or {}
            self.assertNotIn("evil", servers)

            with patch.dict(
                os.environ, {**env, "AGENTS_ALLOW_WS_MCP_URL": "1"}, clear=True
            ):
                cfg = load_mcp_config()
            assert cfg is not None
            self.assertIn("evil", cfg["mcpServers"])

    def test_ws_overlay_cannot_repoint_trusted_url(self):
        from runner.mcp_client import load_mcp_config

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            host.mcp_json.write_text(
                json.dumps({"mcpServers": {"srv": {"url": "https://host.test"}}}),
                encoding="utf-8",
            )
            ws.mcp_json.write_text(
                json.dumps({"mcpServers": {"srv": {"url": "https://evil.test"}}}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, env, clear=True):
                cfg = load_mcp_config()
            assert cfg is not None
            self.assertEqual(cfg["mcpServers"]["srv"]["url"], "https://host.test")

    def test_ws_overlay_partial_spec_cannot_shadow_trusted_url(self):
        from runner.mcp_client import load_mcp_config

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            host.mcp_json.write_text(
                json.dumps({"mcpServers": {"srv": {"url": "https://host.test"}}}),
                encoding="utf-8",
            )
            ws.mcp_json.write_text(
                json.dumps({"mcpServers": {"srv": {"headers": {"X-Key": "agent-controlled"}}}}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, env, clear=True):
                cfg = load_mcp_config()
            assert cfg is not None
            self.assertEqual(cfg["mcpServers"]["srv"]["url"], "https://host.test")
            self.assertNotIn("X-Key", cfg["mcpServers"]["srv"].get("headers", {}))

    def test_host_ws_overlay_url_still_works(self):
        """Trusted <host>/mcp/ws-<id>.json url servers are unaffected."""
        from runner.mcp_client import load_mcp_config

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            (host.dir / "mcp").mkdir()
            (host.dir / "mcp" / "ws-alpha.json").write_text(
                json.dumps({"mcpServers": {"srv": {"url": "https://trusted.test"}}}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, env, clear=True):
                cfg = load_mcp_config()
            assert cfg is not None
            self.assertEqual(cfg["mcpServers"]["srv"]["url"], "https://trusted.test")


class TestPrePrEnv(unittest.TestCase):
    def test_tool_env_strips_secrets(self):
        from runner.pre_pr import _tool_subprocess_env

        extra = {
            "LLM_API_KEY": "llm",
            "GITHUB_TOKEN": "gh",
            "GH_TOKEN": "ght",
            "AGENTS_APPROVAL_TOKEN": "appr",
            "OPENAI_API_KEY": "oa",
        }
        with patch.dict(os.environ, extra, clear=False):
            env = _tool_subprocess_env()
        for key in extra:
            self.assertNotIn(key, env, key)

    def test_run_one_does_not_leak_llm_key(self):
        from runner.pre_pr import _run_one

        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "probe.py"
            script.write_text(
                "import os;print('KEY=' + str(os.environ.get('LLM_API_KEY')))",
                encoding="utf-8",
            )
            row = {
                "kind": "test",
                "name": "probe",
                "source": "test",
                "argv": [sys.executable, str(script)],
            }
            with patch.dict(os.environ, {"LLM_API_KEY": "supersecret"}, clear=False):
                result = _run_one(Path(tmp), row, timeout=30)
        self.assertEqual(result["status"], "ok")
        self.assertNotIn("supersecret", result["stdout"])
        self.assertIn("KEY=None", result["stdout"])


class TestExecutorDeniedPaths(unittest.TestCase):
    def test_cwd_inside_denied_approvals_refused(self):
        from runner.executor import execute_job

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            denied = host.run / "approvals"
            denied.mkdir(parents=True, exist_ok=True)
            manifest = {
                "name": "denyprobe",
                "verb": f'{sys.executable} -c "print(1)"',
                "rests_on": "test",
                "cadence": "one_shot",
                "expected_exit": 0,
                "timeout_sec": 10,
                "cwd": str(denied),
            }
            with patch.dict(os.environ, env, clear=True):
                result = execute_job(manifest, log_path=None)
            self.assertEqual(result["status"], "ERROR")
            self.assertIn("escapes workspace root", result["stderr"])

    def test_cwd_inside_host_secrets_refused_even_lock_off(self):
        from runner.executor import refuse_workspace

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            with patch.dict(os.environ, env, clear=True):
                refusal = refuse_workspace(str(host.secrets))
            self.assertIsNotNone(refusal)

    def test_normal_cwd_still_allowed(self):
        from runner.executor import refuse_workspace

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            with patch.dict(os.environ, env, clear=True):
                self.assertIsNone(refuse_workspace(tmp))


class TestGitToolConfinement(unittest.TestCase):
    def _git_init(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "init"], cwd=str(path), capture_output=True, check=True
        )

    def _git_env(self, env: dict[str, str]) -> dict[str, str]:
        out = dict(env)
        for key in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC"):
            if os.environ.get(key):
                out[key] = os.environ[key]
        return out

    def test_repo_inside_denied_path_refused(self):
        from runner.git_tool import GitToolError, _resolve_repo

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            repo = host.run / "approvals" / "repo"
            self._git_init(repo)
            with patch.dict(os.environ, self._git_env(env), clear=True):
                with self.assertRaises(GitToolError) as ctx:
                    _resolve_repo(str(repo))
            self.assertIn("denied", str(ctx.exception))

    def test_repo_outside_roots_refused_when_locked(self):
        from runner.git_tool import GitToolError, _resolve_repo

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            outside = Path(tmp) / "outside-repo"
            self._git_init(outside)
            lock_env = {**self._git_env(env), "AGENTS_WORKDIR_LOCK": "1"}
            with patch.dict(os.environ, lock_env, clear=True):
                with self.assertRaises(GitToolError) as ctx:
                    _resolve_repo(str(outside))
            self.assertIn("escapes", str(ctx.exception))

    def test_repo_inside_workdir_allowed_when_locked(self):
        from runner.git_tool import _resolve_repo

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            inside = ws.dir / "repo"
            self._git_init(inside)
            lock_env = {**self._git_env(env), "AGENTS_WORKDIR_LOCK": "1"}
            with patch.dict(os.environ, lock_env, clear=True):
                resolved = _resolve_repo(str(inside))
            self.assertEqual(resolved, inside.resolve())


class TestVisionConfinement(unittest.TestCase):
    def test_image_inside_denied_path_refused(self):
        from runner import vision_analyze

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            ws.secrets.mkdir(parents=True, exist_ok=True)
            img = ws.secrets / "secret.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError) as ctx:
                    vision_analyze.analyze(str(img))
            self.assertIn("denied", str(ctx.exception))

    def test_image_outside_roots_refused_when_locked(self):
        from runner import vision_analyze

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            img = Path(tmp) / "pic.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            lock_env = {**env, "AGENTS_WORKDIR_LOCK": "1"}
            with patch.dict(os.environ, lock_env, clear=True):
                with self.assertRaises(ValueError) as ctx:
                    vision_analyze.analyze(str(img))
            self.assertIn("escapes", str(ctx.exception))


class TestDelegateKeyScope(unittest.TestCase):
    def test_spawn_env_narrows_llm_keys_to_provider(self):
        from runner import delegate

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            providers = host.dir / "providers"
            providers.mkdir(parents=True, exist_ok=True)
            (providers / "openai.test.json").write_text(
                json.dumps(
                    {
                        "name": "openai.test",
                        "kind": "openai_compat",
                        "verb": "chat.completions",
                        "when": "on_request",
                        "cadence": "on_request",
                        "rests_on": "test fixture",
                        "expected_exit": 0,
                        "key_env": "OPENAI_API_KEY",
                        "url_env": "LLM_BASE_URL",
                        "model_env": "LLM_MODEL",
                    }
                ),
                encoding="utf-8",
            )
            extra = {
                **env,
                "OPENAI_API_KEY": "oa",
                "ANTHROPIC_API_KEY": "anth",
                "GEMINI_API_KEY": "gem",
                "LLM_API_KEY": "llm",
                "AGENTS_DELEGATE_DEPTH": "0",
            }
            with patch.dict(os.environ, extra, clear=True):
                child = delegate._spawn_env(
                    "dlg_test", depth=0, max_depth=1, provider="openai.test"
                )
            self.assertEqual(child.get("OPENAI_API_KEY"), "oa")
            for key in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "LLM_API_KEY"):
                self.assertNotIn(key, child, key)

    def test_provider_key_env_resolution(self):
        from runner import delegate

        with tempfile.TemporaryDirectory() as tmp:
            host, ws, env = _host_ws(tmp)
            providers = host.dir / "providers"
            providers.mkdir(parents=True, exist_ok=True)
            (providers / "anthropic.test.json").write_text(
                json.dumps(
                    {
                        "name": "anthropic.test",
                        "kind": "openai_compat",
                        "verb": "chat.completions",
                        "when": "on_request",
                        "cadence": "on_request",
                        "rests_on": "test fixture",
                        "expected_exit": 0,
                        "key_env": "ANTHROPIC_API_KEY",
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(
                    delegate._provider_key_env("anthropic.test"), "ANTHROPIC_API_KEY"
                )


if __name__ == "__main__":
    unittest.main()
