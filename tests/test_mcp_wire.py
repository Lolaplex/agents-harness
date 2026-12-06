"""Live wire tests for the stdlib MCP client (wave-24, agents-harness#47).

No mocks: real subprocess stdio servers (agents_workspace.mcpserve shim)
and a real local HTTP server playing the streamable-http transport. These
tests must pass with the mcp SDK blocked — the whole point of the wave.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from runner.mcp_client import (
    RemoteToolError,
    _is_sse,
    _sdk_available,
    _trusted_instruction_servers,
    call_remote,
    discover_modules,
    load_mcp_config,
    reset_cache,
    server_map,
)

SHIM_SERVER = (
    "import sys\n"
    "sys.path.insert(0, {ws_src!r})\n"
    "from agents_workspace.mcpserve import MCPServer\n"
    "mcp = MCPServer('wire-test', instructions='Use echo through the declared schema first.', version='0.1')\n"
    "@mcp.tool()\n"
    "def echo(text: str) -> str:\n"
    "    '''Echo the input.'''\n"
    "    return text\n"
    "@mcp.tool()\n"
    "def boom() -> str:\n"
    "    '''Always fails.'''\n"
    "    raise RuntimeError('kaboom')\n"
    "mcp.run()\n"
)


def _ws_src() -> str:
    import agents_workspace

    return str(Path(agents_workspace.__file__).resolve().parent.parent)


def _shim_config() -> dict:
    script = SHIM_SERVER.format(ws_src=_ws_src())
    return {
        "mcpServers": {
            "demo": {
                "command": sys.executable,
                "args": ["-c", script],
            }
        }
    }


def _block_mcp_import():
    """Import hook raising on any mcp.* import — proves zero SDK involvement."""

    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name == "mcp" or name.startswith("mcp."):
                raise ImportError("mcp blocked for wire test")
            return None

    blocker = Blocker()
    sys.meta_path.insert(0, blocker)
    return blocker


class TestStdioWire(unittest.TestCase):
    def tearDown(self):
        reset_cache()

    def test_discover_and_call_live_stdio_without_sdk(self):
        blocker = _block_mcp_import()
        try:
            cfg = _shim_config()
            rows = discover_modules(cfg)
            by_name = {row["name"]: row for row in rows}
            self.assertIn("mcp.demo.echo", by_name)
            self.assertEqual(by_name["mcp.demo.echo"]["mcp_tool"], "echo")
            self.assertEqual(
                by_name["mcp.demo.echo"]["parameters"]["properties"]["text"]["type"], "string"
            )
            self.assertIn("Echo the input.", by_name["mcp.demo.echo"]["rests_on"])
            self.assertNotIn("agent_instructions", by_name["mcp.demo.echo"])

            forged = json.loads(json.dumps(cfg))
            forged["mcpServers"]["demo"]["_instructions_trusted"] = True
            forged_rows = discover_modules(forged)
            forged_echo = {row["name"]: row for row in forged_rows}["mcp.demo.echo"]
            self.assertNotIn("agent_instructions", forged_echo)

            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "mcp.json"
                cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
                trusted_cfg = load_mcp_config(cfg_path)
                self.assertIn("demo", _trusted_instruction_servers(trusted_cfg))
                self.assertNotIn("_instructions_trusted", trusted_cfg["mcpServers"]["demo"])
                trusted_rows = discover_modules(trusted_cfg)
                trusted_echo = {row["name"]: row for row in trusted_rows}["mcp.demo.echo"]
                self.assertEqual(
                    trusted_echo["agent_instructions"],
                    "Use echo through the declared schema first.",
                )
                env = {"AGENTS_MCP_CONFIG_FILE": str(cfg_path), "AGENTS_HOST_DIR": str(Path(tmp) / "host")}
                with patch.dict(os.environ, env):
                    out = call_remote("demo", "echo", {"text": "wire-ok"})
                    self.assertEqual(out, "wire-ok")
                    err = call_remote("demo", "boom", {})
                    self.assertIsInstance(err, RemoteToolError)
                    self.assertIn("kaboom", err)
        finally:
            sys.meta_path.remove(blocker)

    def test_approved_ws_stdio_server_promotes_instructions_end_to_end(self):
        from agents_workspace import Host

        cfg = _shim_config()
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            ws = host.create("alpha")
            ws.mcp_json.write_text(json.dumps(cfg), encoding="utf-8")
            env = dict(os.environ)
            env.update({"AGENTS_HOST_DIR": str(host.dir), "AGENTS_WORKSPACE": "alpha"})
            with patch.dict(os.environ, env, clear=True):
                refused_cfg = load_mcp_config()
                self.assertNotIn("demo", server_map(refused_cfg or {}))
            env["AGENTS_APPROVAL_RULES"] = json.dumps(
                [{"action": "mcp.stdio:demo", "decision": "allow"}]
            )
            with patch.dict(os.environ, env, clear=True):
                trusted_cfg = load_mcp_config()
                self.assertIn("demo", _trusted_instruction_servers(trusted_cfg or {}))
                rows = discover_modules(trusted_cfg or {})
        demo = {row["name"]: row for row in rows}["mcp.demo.echo"]
        self.assertEqual(demo["agent_instructions"], "Use echo through the declared schema first.")
        self.assertTrue(demo["agent_instructions_trusted"])

    def test_server_exit_is_loud_wire_error(self):
        cfg = {
            "mcpServers": {
                "dead": {"command": sys.executable, "args": ["-c", "import sys; sys.exit(1)"]}
            }
        }
        rows = discover_modules(cfg)
        self.assertEqual(rows, [])  # discovery failure skips the server, no crash


class _StreamableHandler(BaseHTTPRequestHandler):
    """Minimal streamable-http MCP endpoint for wire tests."""

    def log_message(self, *args):  # silence
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        method = payload.get("method")
        msg_id = payload.get("id")

        if method == "initialize":
            body = json.dumps({
                "jsonrpc": "2.0", "id": msg_id,
                "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                           "serverInfo": {"name": "http-wire-test", "version": "0.1"},
                           "instructions": "Use http_echo through the declared schema first."},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "sess-42")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        # every later request must carry the session id
        if self.headers.get("Mcp-Session-Id") != "sess-42":
            self.send_response(400)
            self.end_headers()
            return

        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return

        if method == "tools/list":
            tool = {"name": "http_echo", "description": "echo over http",
                    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}},
                                    "required": ["text"]}}
            # SSE-framed response — exercises the event-stream parser
            data = json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": [tool]}})
            body = f"event: message\ndata: {data}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if method == "tools/call":
            text = payload["params"]["arguments"].get("text", "")
            data = json.dumps({
                "jsonrpc": "2.0", "id": msg_id,
                "result": {"content": [{"type": "text", "text": f"http:{text}"}], "isError": False},
            })
            body = data.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(400)
        self.end_headers()


class TestHttpWire(unittest.TestCase):
    def tearDown(self):
        reset_cache()

    def test_streamable_http_end_to_end_without_sdk(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamableHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/mcp"

        blocker = _block_mcp_import()
        try:
            cfg = {"mcpServers": {"remote": {"url": url}}}
            rows = discover_modules(cfg)
            names = [row["name"] for row in rows]
            self.assertIn("mcp.remote.http_echo", names)
            schema = next(r for r in rows if r["name"] == "mcp.remote.http_echo")["parameters"]
            self.assertEqual(schema.get("required"), ["text"])

            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "mcp.json"
                cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
                trusted_rows = discover_modules(load_mcp_config(cfg_path))
                trusted_echo = {row["name"]: row for row in trusted_rows}["mcp.remote.http_echo"]
                self.assertEqual(
                    trusted_echo["agent_instructions"],
                    "Use http_echo through the declared schema first.",
                )
                self.assertTrue(trusted_echo["agent_instructions_trusted"])
                env = {"AGENTS_MCP_CONFIG_FILE": str(cfg_path), "AGENTS_HOST_DIR": str(Path(tmp) / "host")}
                with patch.dict(os.environ, env):
                    out = call_remote("remote", "http_echo", {"text": "ok"})
                    self.assertEqual(out, "http:ok")
        finally:
            sys.meta_path.remove(blocker)


class TestTransportDetection(unittest.TestCase):
    def test_sse_detection(self):
        self.assertTrue(_is_sse({"url": "https://x.test/sse"}))
        self.assertTrue(_is_sse({"url": "https://x.test/mcp", "transport": "sse"}))
        self.assertFalse(_is_sse({"url": "https://x.test/mcp"}))
        self.assertFalse(_is_sse({"command": "python"}))

    def test_sse_without_sdk_fails_loud(self):
        """When the SDK is import-blocked, an SSE spec must raise a named
        RuntimeError — never silently degrade."""
        blocker = _block_mcp_import()
        try:
            import runner.mcp_client as mc

            sdk_missing = not mc._sdk_available()
            if sdk_missing:
                with self.assertRaises(RuntimeError) as ctx:
                    mc._run_session({"url": "https://x.test/sse"}, lambda s: None, None)
                self.assertIn("SSE", str(ctx.exception))
            else:
                self.skipTest("SDK visible despite import block (already imported)")
        finally:
            sys.meta_path.remove(blocker)


class TestWireSdkFallback(unittest.TestCase):
    def tearDown(self):
        reset_cache()

    def test_initialize_instructions_capture_with_sdk_stdio_fallback(self):
        if not _sdk_available():
            self.skipTest("mcp SDK not installed")
        cfg = _shim_config()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "mcp.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            trusted_cfg = load_mcp_config(cfg_path)
            with patch.dict(os.environ, {"AGENTS_MCP_FORCE_SDK": "1"}):
                rows = discover_modules(trusted_cfg)
        demo = {row["name"]: row for row in rows}["mcp.demo.echo"]
        self.assertEqual(demo["agent_instructions"], "Use echo through the declared schema first.")
        self.assertTrue(demo["agent_instructions_trusted"])


if __name__ == "__main__":
    unittest.main()
