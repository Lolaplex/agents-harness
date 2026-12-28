"""One stdio MCP server can be stopped without touching the others."""
from __future__ import annotations

import sys

from runner import mcp_client

SERVER = '''
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2025-06-18", "capabilities": {}, "tools": []}}), flush=True)
'''


def test_closing_one_server_leaves_the_other_running(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    specs = [{"command": sys.executable, "args": [str(script), name]} for name in ("a", "b")]
    try:
        for spec in specs:
            mcp_client._wire_session(spec, lambda s: s.list_tools())
        procs = [mcp_client._STDIO_POOL[mcp_client._stdio_pool_key(spec)][1]._proc for spec in specs]
        mcp_client.close_mcp_wire(specs[0])
        assert procs[0].poll() is not None
        assert procs[1].poll() is None
        mcp_client.close_mcp_wire(specs[0])  # nothing left to stop
    finally:
        mcp_client.close_mcp_wire_pool()
