"""OPS-A2A harness persona semantics and routing telemetry."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host

from runner.delivery import SIDEBAND_PREFIX
from runner.loop import main as loop_main
from runner.modules import list_modules
from runner.providers import CompletionResult


def _sideband(text: str) -> list[dict]:
    return [
        json.loads(line[len(SIDEBAND_PREFIX):])
        for line in text.splitlines()
        if line.startswith(SIDEBAND_PREFIX)
    ]


class TestPersonaCapabilitySemantics(unittest.TestCase):
    def test_persona_rows_carry_compact_api_contract_and_bounded_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            ws = host.create("ws1", persona="default")
            for pid in ("cos", "ops"):
                folder = ws.personas / pid
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "persona.json").write_text(
                    json.dumps({"id": pid, "role": "operations"}), encoding="utf-8"
                )
            rows = list_modules(workspace=ws)
            persona_rows = {
                row["name"]: row
                for row in rows
                if row["name"] in {
                    "persona.list", "persona.inbox", "persona.send", "persona.ask", "persona.handoff"
                }
            }
            self.assertEqual(len(persona_rows), 5)
            row = persona_rows["persona.send"]
            self.assertTrue(row["agent_instructions_trusted"])
            text = row["agent_instructions"]
            self.assertIn("persona.send is asynchronous", text)
            self.assertIn("persona.ask is synchronous consultation", text)
            self.assertIn("persona.handoff transfers task ownership", text)
            self.assertIn("cos (operations)", text)
            self.assertIn("ops (operations)", text)
            self.assertNotIn("trigger", text.lower())
            for other in persona_rows.values():
                self.assertEqual(other["agent_instructions"], text)

    def test_large_roster_stays_bounded_and_defers_to_persona_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            ws = host.create("ws1", persona="default")
            for idx in range(10):
                pid = f"p{idx}"
                folder = ws.personas / pid
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "persona.json").write_text(json.dumps({"id": pid}), encoding="utf-8")
            row = next(row for row in list_modules(workspace=ws) if row["name"] == "persona.list")
            text = row["agent_instructions"]
            self.assertIn("call persona.list", text)
            self.assertNotIn("p9", text)


class TestRouteDecidedTelemetry(unittest.TestCase):
    def test_route_event_records_tier_catalog_sequence_and_first_action(self):
        calls = [
            {"id": "c1", "type": "function", "function": {"name": "list_catalog", "arguments": '{"query":"persona"}'}},
            {"id": "c2", "type": "function", "function": {"name": "load_schema", "arguments": '{"name":"persona.list"}'}},
            {"id": "c3", "type": "function", "function": {"name": "call_job", "arguments": '{"name":"persona.list","arguments":{}}'}},
        ]

        class SequenceProvider:
            def __init__(self):
                self.count = 0

            def complete(self, _req):
                idx = self.count
                self.count += 1
                if idx < len(calls):
                    return CompletionResult(text="", tool_calls=[calls[idx]])
                return CompletionResult(text="done")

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
                "AGENTS_PERSONA": "default",
            }
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, env, clear=False), patch(
                "runner.loop.get_provider", return_value=SequenceProvider()
            ), redirect_stdout(out), redirect_stderr(err):
                rc = loop_main([
                    "--channel", "telegram",
                    "--user", "ops-test",
                    "--new-session",
                    "--message", "inspect persona routing",
                    "--complete",
                    "--provider", "echo",
                    "--deliver", "buffered",
                ])
            self.assertEqual(rc, 0, err.getvalue())
            events = _sideband(err.getvalue())
            route = [event for event in events if event.get("type") == "route.decided"]
            self.assertEqual(len(route), 1)
            row = route[0]
            self.assertEqual(row["tier"], "agent")
            self.assertEqual(row["attachments"], 0)
            self.assertGreater(row["catalog_rows"], 0)
            self.assertEqual(row["tool_sequence"], ["list_catalog", "load_schema", "call_job"])
            self.assertIsInstance(row["time_to_first_action"], float)

            trailer = out.getvalue().split("---agents-loop-trailer---\n")[-1]
            session = json.loads(trailer)["session"]
            with patch.dict(os.environ, env, clear=False):
                from agents_traces.store import TraceStore

                traced = [
                    event for event in TraceStore().get_events_for_session(session)
                    if event.type == "route.decided"
                ]
            self.assertEqual(len(traced), 1)
            self.assertEqual(traced[0].metadata["tool_sequence"], ["list_catalog", "load_schema", "call_job"])


if __name__ == "__main__":
    unittest.main()
