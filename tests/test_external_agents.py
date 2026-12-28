"""A foreign ACP agent must know the rules and get the tools of its place."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runner import orchestrator

ROOT = Path(__file__).resolve().parents[1]


def _tools(mode: str) -> set[str]:
    """Tool names a real MCP client sees on a server started in this mode."""
    rows = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "t", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    with tempfile.TemporaryDirectory() as home:
        out = subprocess.run(
            [sys.executable, "-m", "runner.mcp_server"], cwd=ROOT, text=True, timeout=60,
            input="".join(json.dumps(row) + "\n" for row in rows), capture_output=True,
            env={**os.environ, "AGENTS_HOST_DIR": home, "AGENTS_ORCHESTRATOR_MODE": mode})
    for line in out.stdout.splitlines():
        row = json.loads(line)
        if row.get("id") == 2:
            return {tool["name"] for tool in row["result"]["tools"]}
    raise AssertionError(out.stderr[-500:])


class TestExternalAgents(unittest.TestCase):
    def test_only_a_lead_gets_the_tools_to_hand_out_work(self):
        hand_out = {"specialist_list", "specialist_delegate", "specialist_spawn"}
        self.assertLessEqual(hand_out | {"persona_ask"}, _tools("lead"))
        worker = _tools("worker")
        self.assertIn("persona_ask", worker)
        self.assertFalse(hand_out & worker)

    def test_delegate_runs_the_normal_job_path(self):
        from runner import mcp_server

        with patch.object(mcp_server, "_cordis_job", return_value="ok") as job:
            mcp_server.specialist_delegate("helper", "Build it", title="Parser", continue_task="task-1")
        self.assertEqual(job.call_args.args, ("specialist.delegate", {
            "specialist": "helper", "task_brief": "Build it",
            "title": "Parser", "continue_task": "task-1"}))

    def test_note_carries_rules_and_role(self):
        with patch.dict(os.environ, {"AGENTS_ORCHESTRATOR_MODE": "lead"}):
            self.assertIn(orchestrator.LEAD_PROMPT_NOTE, orchestrator.external_note("default"))
        with patch.dict(os.environ, {"AGENTS_ORCHESTRATOR_MODE": "worker"}), \
                patch("runner.personas.load_persona", return_value={"system_append": "You check sums."}):
            note = orchestrator.external_note("checker")
        self.assertIn(orchestrator.WORKER_PROMPT_NOTE, note)
        self.assertIn("You check sums.", note)
        with patch.dict(os.environ, {"AGENTS_ORCHESTRATOR_MODE": "0"}):
            self.assertEqual(orchestrator.external_note("checker"), "")

    def test_every_chat_tells_who_the_user_is_but_no_room_and_no_job(self):
        profile = {"display": "Ada", "work": "", "timezone": "Europe/Berlin", "did": "did:key:x"}
        with patch("runner.user_profile.load_user_profile", return_value=profile):
            for mode in ("", "lead"):
                with patch.dict(os.environ, {"AGENTS_ORCHESTRATOR_MODE": mode, "AGENTS_ROOM_MODE": ""}):
                    note = orchestrator.external_note("default")
                self.assertIn("Name: Ada\nTime zone: Europe/Berlin", note)
                self.assertNotIn("did:key", note)
            with patch.dict(os.environ, {"AGENTS_ORCHESTRATOR_MODE": "", "AGENTS_ROOM_MODE": "1"}):
                self.assertEqual(orchestrator.external_note("default"), "")
            with patch.dict(os.environ, {"AGENTS_ORCHESTRATOR_MODE": "worker", "AGENTS_ROOM_MODE": ""}):
                self.assertNotIn("Ada", orchestrator.external_note("checker"))

    def test_child_turn_of_an_external_agent_goes_through_the_relay(self):
        from runner import delegate

        started = []

        def run(argv, **_kwargs):
            started.append(argv)
            return subprocess.CompletedProcess(argv, 0)

        kinds = {"acp.devin": "acp-agent", "openrouter": "openai"}
        for provider in kinds:
            with tempfile.TemporaryDirectory() as root, \
                    patch.object(delegate, "_dir", return_value=Path(root)), \
                    patch.object(delegate, "_recompute_ledger"), \
                    patch("runner.providers.find_provider", side_effect=lambda name: {"kind": kinds[name]}), \
                    patch.object(delegate.subprocess, "run", side_effect=run):
                (Path(root) / "meta.json").write_text(json.dumps(
                    {"session": "ses", "task": "Which one?", "provider": provider, "persona": "researcher"}))
                self.assertEqual(delegate._run_supervisor("dlg_1"), 0)
        external, built_in = started
        self.assertEqual(external[1:4], ["-m", "agents_relay", "acp-run"])
        self.assertIn("--persona=researcher", external)
        self.assertNotIn("--detached-session", external)
        self.assertEqual(built_in[1:3], ["-m", "runner.loop"])


if __name__ == "__main__":
    unittest.main()
