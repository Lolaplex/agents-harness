"""Tests for structural fast router, prefix-cache preservation, keep-alive pool,
in-process terminal file tools, parallel read-only tool calls, and catalog cache."""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from unittest.mock import patch

from runner import catalog, executor, loop, providers
from runner.router import classify_turn, is_pure_conversational


def test_structural_router_handles_dialects_without_whitelist():
    for greeting in ("Hallöle", "Heyho!", "Servusle", "Mahlzeit", "Dankeschön!", "Na wie läufts?", "Jo passt"):
        assert is_pure_conversational(greeting) is True, f"expected conversational: {greeting}"
        assert classify_turn(greeting, mode="auto", history_has_tools=False) == "fast"
        assert classify_turn(greeting, mode="auto", history_has_tools=True) == "fast"

        # Prior-session / technical / action prompts still escalate safely to agent.
        for agent_prompt in (
            "tell me more about the prior approach",
            "fix this bug",
            "read README.md",
            "check the server logs",
        ):
            assert is_pure_conversational(agent_prompt) is False, f"unexpected pure conversational: {agent_prompt}"
            assert classify_turn(agent_prompt, mode="auto", history_has_tools=False) == "agent"
        assert is_pure_conversational("warum ist der fehler passiert?") is False
        assert classify_turn("warum ist der fehler passiert?", mode="auto", history_has_tools=True) == "agent"


def test_preserve_prefix_system_keeps_messages0_static_across_turns():
    turn1 = [
        {"role": "system", "content": "STATIC_SYSTEM_PROMPT"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply1"},
        {"role": "system", "content": "<clock>2026-12-10T12:00:01Z</clock>"},
        {"role": "system", "content": "<recall>item A</recall>"},
        {"role": "user", "content": "second"},
    ]
    turn2 = [
        {"role": "system", "content": "STATIC_SYSTEM_PROMPT"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply1"},
        {"role": "system", "content": "<clock>2026-12-10T12:00:59Z</clock>"},
        {"role": "system", "content": "<recall>item B</recall>"},
        {"role": "user", "content": "third"},
    ]
    out1 = providers._preserve_prefix_system(turn1)
    out2 = providers._preserve_prefix_system(turn2)

    assert out1[0] == {"role": "system", "content": "STATIC_SYSTEM_PROMPT"}
    assert out2[0] == {"role": "system", "content": "STATIC_SYSTEM_PROMPT"}
    # Zero mid-conversation system entries (strict llama.cpp/Jinja compatible).
    assert [m["role"] for m in out1] == ["system", "user", "assistant", "user"]
    assert "<clock>2026-12-10T12:00:01Z</clock>" in out1[-1]["content"]
    assert out1[-1]["content"].endswith("second")


def test_keepalive_pool_reuses_tcp_connection():
    seen_ports: list[int] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            seen_ports.append(self.client_address[1])
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    pool = providers._KeepAlivePool()
    try:
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        for _ in range(2):
            req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with pool.request(req, timeout=5.0) as resp:
                assert json.loads(resp.read().decode("utf-8")) == {"ok": True}
        assert len(seen_ports) == 2
        assert seen_ports[0] == seen_ports[1], f"expected reused TCP socket, got ports {seen_ports}"
    finally:
        pool.close_all()
        server.shutdown()
        server.server_close()


def test_inproc_terminal_executes_file_tools_without_subprocess():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sample = root / "hello.txt"
        sample.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        env = {"AGENTS_WORKDIR": str(root)}

        res_read = executor._try_inproc_terminal([sys.executable, "-m", "agents_terminal", "read", "hello.txt"], root, env)
        assert res_read is not None and res_read[0] == 0 and "beta" in res_read[1]

        res_grep = executor._try_inproc_terminal([sys.executable, "-m", "agents_terminal", "grep", "beta", "."], root, env)
        assert res_grep is not None and res_grep[0] == 0 and "hello.txt" in res_grep[1]

        res_edit = executor._try_inproc_terminal(
            [sys.executable, "-m", "agents_terminal", "edit", "hello.txt", "--old", "beta", "--new", "BETA2"],
            root,
            env,
        )
        assert res_edit is not None and res_edit[0] == 0
        assert "BETA2" in sample.read_text(encoding="utf-8")

        # Shell `run` and remote/container drivers must keep using subprocess.
        assert executor._try_inproc_terminal([sys.executable, "-m", "agents_terminal", "run", "--", "echo", "hi"], root, env) is None
        assert executor._try_inproc_terminal(
            [sys.executable, "-m", "agents_terminal", "read", "hello.txt"],
            root,
            {"AGENTS_WORKDIR": str(root), "AGENTS_TERMINAL_DRIVER": "openshell"},
        ) is None


def test_parallel_readonly_tool_calls_run_concurrently_in_order():
    from runner.cordis_tools import CordisOutcome

    def slow_readonly(_name, call, **_kw):
        time.sleep(0.12)
        cid = call["id"]
        return CordisOutcome(text=f"out:{cid}", tool="list_catalog", arguments={}, mutating=False, success=True)

    calls = [
        {"id": "c1", "function": {"name": "list_catalog", "arguments": '{"query": "a"}'}},
        {"id": "c2", "function": {"name": "list_catalog", "arguments": '{"query": "b"}'}},
        {"id": "c3", "function": {"name": "list_catalog", "arguments": '{"query": "c"}'}},
    ]
    with patch.object(loop, "run_cordis_tool", side_effect=slow_readonly), patch.object(loop, "_record_tool"):
        t0 = time.perf_counter()
        msgs = loop._run_tool_calls(calls, session="ses_par")
        elapsed = time.perf_counter() - t0

    assert [m["tool_call_id"] for m in msgs] == ["c1", "c2", "c3"]
    assert "out:c1" in msgs[0]["content"]
    assert "out:c2" in msgs[1]["content"]
    assert "out:c3" in msgs[2]["content"]
    assert elapsed < 0.30, f"expected 3x 120ms readonly calls in parallel (<0.30s), took {elapsed:.3f}s"


def test_catalog_fast_mem_skips_fingerprint_within_window():
    with tempfile.TemporaryDirectory() as tmp:
        mod_dir = Path(tmp) / "mods"
        mod_dir.mkdir()
        catalog._CACHE_MEM.clear()
        calls = {"load": 0, "fp": 0}
        real_fp = catalog.catalog_fingerprint

        def counting_fp(*a, **kw):
            calls["fp"] += 1
            return real_fp(*a, **kw)

        def loader():
            calls["load"] += 1
            return [{"name": "demo.tool", "kind": "mcp"}]

        with patch.dict(os.environ, {"AGENTS_HOST_DIR": tmp}, clear=False):
            with patch.object(catalog, "catalog_fingerprint", side_effect=counting_fp):
                first = catalog.cached_catalog_modules(module_dirs=[mod_dir], loader=loader)
                second = catalog.cached_catalog_modules(module_dirs=[mod_dir], loader=loader)
        assert first == second == [{"name": "demo.tool", "kind": "mcp"}]
        assert calls["load"] == 1
        # Initial miss calls fingerprint before+after load (2); immediate repeat calls 0!
        assert calls["fp"] == 2
