"""Deterministic entry-workspace fallback for config readers."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host

from runner.mcp_client import load_mcp_config, reset_cache
from runner.workspace_config import config_documents


def _env(host: Host, **extra: str) -> dict[str, str]:
    env = {
        "AGENTS_HOST_DIR": str(host.dir),
        "AGENTS_ALLOW_WS_MCP_URL": "1",
    }
    env.update(extra)
    return env


def _write_layers(ws, name: str, action: str) -> None:
    ws.config.write_text(
        json.dumps({"approval": {"rules": [{"action": action, "decision": "deny"}]}}),
        encoding="utf-8",
    )
    ws.mcp_json.write_text(
        json.dumps({"mcpServers": {name: {"url": f"https://{name}.test/mcp"}}}),
        encoding="utf-8",
    )


def _config_action() -> str:
    for doc in config_documents():
        rules = doc.get("approval", {}).get("rules", [])
        if rules:
            return str(rules[0]["action"])
    return ""


class TestEntryWorkspaceFallback(unittest.TestCase):
    def tearDown(self):
        reset_cache()

    def test_multi_ws_hex_host_picks_lexicographic_first_for_config_and_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            first = host.create("ws_aaa111222333")
            second = host.create("ws_bbb111222333")
            _write_layers(first, "first", "ws:first")
            _write_layers(second, "second", "ws:second")

            with patch.dict(os.environ, _env(host), clear=True):
                self.assertEqual(_config_action(), "ws:first")
                cfg = load_mcp_config()

            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertIn("first", cfg["mcpServers"])
            self.assertNotIn("second", cfg["mcpServers"])
            self.assertEqual(len(host.list_workspaces()), 2)

    def test_multi_ws_fallback_matches_old_agents_workspace_without_entry_resolver(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            first = host.create("ws_aaa111222333")
            second = host.create("ws_bbb111222333")
            _write_layers(first, "first", "ws:first")
            _write_layers(second, "second", "ws:second")

            with patch.object(Host, "resolve_entry_workspace", None, create=True):
                with patch.dict(os.environ, _env(host), clear=True):
                    self.assertEqual(_config_action(), "ws:first")
                    cfg = load_mcp_config()

            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertIn("first", cfg["mcpServers"])

    def test_explicit_workspace_still_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            first = host.create("ws_aaa111222333")
            second = host.create("ws_bbb111222333")
            _write_layers(first, "first", "ws:first")
            _write_layers(second, "second", "ws:second")

            env = _env(host, AGENTS_WORKSPACE="ws_bbb111222333")
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(_config_action(), "ws:second")
                cfg = load_mcp_config()

            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertIn("second", cfg["mcpServers"])
            self.assertNotIn("first", cfg["mcpServers"])

    def test_unknown_explicit_workspace_raises_instead_of_falling_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            host.create("ws_aaa111222333")
            host.create("ws_bbb111222333")
            env = _env(host, AGENTS_WORKSPACE="missing")

            with patch.dict(os.environ, env, clear=True):
                with self.assertRaisesRegex(ValueError, "unknown workspace id"):
                    config_documents()
                with self.assertRaisesRegex(ValueError, "unknown workspace id"):
                    load_mcp_config()

    def test_single_workspace_host_still_resolves(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            only = host.create("ws_bbb111222333")
            _write_layers(only, "only", "ws:only")

            with patch.dict(os.environ, _env(host), clear=True):
                self.assertEqual(_config_action(), "ws:only")
                cfg = load_mcp_config()

            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertIn("only", cfg["mcpServers"])

    def test_legacy_default_workspace_keeps_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            other = host.create("ws_bbb111222333")
            legacy = host.create("default")
            _write_layers(other, "other", "ws:other")
            _write_layers(legacy, "legacy", "ws:legacy")

            with patch.dict(os.environ, _env(host), clear=True):
                self.assertEqual(_config_action(), "ws:legacy")
                cfg = load_mcp_config()

            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertIn("legacy", cfg["mcpServers"])
            self.assertNotIn("other", cfg["mcpServers"])


if __name__ == "__main__":
    unittest.main()
