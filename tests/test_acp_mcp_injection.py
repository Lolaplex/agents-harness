"""klanker#394: persona.* tools exposed natively on the harness MCP server."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host


class TestHarnessMcpPersonaTools(unittest.TestCase):
    def _server(self):
        from runner import mcp_server

        return mcp_server.mcp

    def _call(self, name: str, arguments: dict):
        server = self._server()
        return server._call_tool({"name": name, "arguments": arguments})

    def test_persona_tools_registered_with_schemas(self):
        server = self._server()
        tools = server._list_tools()["tools"]
        by_name = {t["name"]: t for t in tools}
        for name in ("persona_list", "persona_inbox", "persona_send", "persona_ask", "persona_handoff"):
            self.assertIn(name, by_name)
        schema = by_name["persona_send"]["inputSchema"]
        self.assertEqual(sorted(schema["required"]), ["body", "to"])
        self.assertIn("synchronous", by_name["persona_send"]["description"])

    def test_persona_list_executes_through_cordis_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            ws = host.create("ws1", persona="default")
            folder = ws.personas / "ops"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "persona.json").write_text(json.dumps({"id": "ops"}), encoding="utf-8")
            env = {
                "AGENTS_HOST_DIR": str(host.dir),
                "AGENTS_WORKSPACE": "ws1",
                "AGENTS_PERSONA": "default",
            }
            with patch.dict(os.environ, env, clear=False):
                result = self._call("persona_list", {})
            self.assertFalse(result.get("isError"), result)
            text = "".join(
                str(block.get("text") or "") for block in result.get("content") or []
            )
            self.assertIn("ops", text)

    def test_denied_mutation_surfaces_denial_not_silent_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            host.create("ws1", persona="default")
            env = {
                "AGENTS_HOST_DIR": str(host.dir),
                "AGENTS_WORKSPACE": "ws1",
                "AGENTS_PERSONA": "default",
                "AGENTS_APPROVAL_MODE": "ask",
                "AGENTS_APPROVAL_CMD": f'"{os.sys.executable}" -c "import sys; sys.exit(1)"',
            }
            with patch.dict(os.environ, env, clear=False):
                result = self._call(
                    "persona_send", {"to": "ops", "body": "hi"}
                )
            text = "".join(
                str(block.get("text") or "") for block in result.get("content") or []
            )
            self.assertIn("enied", text)


if __name__ == "__main__":
    unittest.main()
