"""An external agent gets the tools of switched-on plugins, nothing else from the host file."""
from __future__ import annotations

import json
import os
import sys

from agents_workspace import Host

from runner import mcp_client

SERVER = '''
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    result = {"protocolVersion": "2025-06-18", "capabilities": {}}
    if msg["method"] == "tools/list":
        shape = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}
        result = {"tools": [{"name": "add", "description": "Adds.", "annotations": {"readOnlyHint": True}, "inputSchema": shape}]}
    if msg["method"] == "tools/call":
        args = msg["params"]["arguments"]
        result = {"content": [{"type": "text", "text": f"sum={args['a'] + args['b']}"}]}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
'''


def test_plugin_tools_reach_an_external_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTS_HOST_DIR", str(tmp_path / "host"))
    monkeypatch.setenv("AGENTS_KEYRING", "0")
    (tmp_path / "host").mkdir()
    host = Host.from_env()
    host.create("plug", label="plug")
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    entry = {"command": sys.executable, "args": [str(script)]}
    host.mcp_dir.mkdir(exist_ok=True)
    (host.mcp_dir / "ws-plug.json").write_text(json.dumps({"mcpServers": {"plugin-sums.v1": entry, "mine": entry}}))
    env = {key: value for key, value in os.environ.items() if key.startswith("AGENTS_")}
    spec = {"command": sys.executable, "args": ["-m", "runner.mcp_server"], "env": {**env, "AGENTS_WORKSPACE": "plug"}}
    try:
        tools = {row["name"]: row for row in mcp_client._wire_session(spec, lambda s: s.list_tools())}
        assert tools["sums_v1_add"]["inputSchema"]["required"] == ["a", "b"]
        assert "persona_list" in tools
        assert not [name for name in tools if "mine" in name]
        answer = mcp_client._wire_session(spec, lambda s: s.call_tool("sums_v1_add", {"a": 2, "b": 3}))
        assert "sum=5" in json.dumps(answer)
    finally:
        mcp_client.close_mcp_wire_pool()
