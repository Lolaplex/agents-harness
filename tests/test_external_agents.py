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


if __name__ == "__main__":
    unittest.main()
