"""AGENTS_ORCHESTRATOR_MODE lead/worker split."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from runner import session_gate
from runner.cordis_tools import run_cordis_tool
from runner.orchestrator import (
    LEAD_PROMPT_NOTE,
    ORCHESTRATOR_PROMPT_NOTE,
    WORKER_PROMPT_NOTE,
    filter_orchestrator_modules,
    mode,
    orchestrator_module_allowed,
    prompt_note,
    refusal_text,
)


def _call_job(name: str, arguments: dict | None = None) -> dict:
    return {"function": {"arguments": {"name": name, "arguments": arguments or {}}}}


def _env(mode_value: str) -> dict[str, str]:
    return {
        "AGENTS_ORCHESTRATOR_MODE": mode_value,
        "AGENTS_APPROVAL_MODE": "off",
        "AGENTS_APPROVAL_CMD": "",
        "AGENTS_SESSION_BIND_CMD": "",
        "AGENTS_TOOLSET": "",
    }


_ROWS = [
    {"name": "mcp.terminal"},
    {"name": "specialist.list"},
    {"name": "specialist.spawn"},
    {"name": "specialist.delegate"},
    {"name": "job.dispatch"},
    {"name": "job.status"},
    {"name": "mission.create"},
    {"name": "mission.assign"},
    {"name": "mission.list"},
    {"name": "persona.send"},
    {"name": "persona.handoff"},
    {"name": "persona.ask"},
    {"name": "persona.list"},
    {"name": "mcp.memory.search"},
    {"name": "memory"},
]


class TestLeadMode(unittest.TestCase):
    def test_lead_filters_nothing(self):
        with patch.dict(os.environ, _env("lead"), clear=False):
            names = [row["name"] for row in filter_orchestrator_modules(_ROWS)]
        self.assertEqual(names, [row["name"] for row in _ROWS])

    def test_lead_allows_everything_inline(self):
        with patch.dict(os.environ, _env("lead"), clear=False):
            for row in _ROWS:
                with self.subTest(name=row["name"]):
                    self.assertTrue(orchestrator_module_allowed(row))

    def test_lead_prompt_note(self):
        with patch.dict(os.environ, _env("lead"), clear=False):
            self.assertEqual(mode(), "lead")
            self.assertEqual(prompt_note(), LEAD_PROMPT_NOTE)
            self.assertIn("You lead this conversation.", LEAD_PROMPT_NOTE)


class TestWorkerMode(unittest.TestCase):
    def setUp(self) -> None:
        session_gate._reset_for_tests()

    def tearDown(self) -> None:
        session_gate._reset_for_tests()

    def test_worker_removes_exactly_handout_tools(self):
        with patch.dict(os.environ, _env("worker"), clear=False):
            names = {row["name"] for row in filter_orchestrator_modules(_ROWS)}
        self.assertEqual(
            names,
            {
                "mcp.terminal",
                "specialist.list",
                "mission.list",
                "persona.ask",
                "persona.list",
                "mcp.memory.search",
                "memory",
            },
        )

    def test_worker_keeps_terminal_persona_ask_specialist_list_memory(self):
        with patch.dict(os.environ, _env("worker"), clear=False):
            for name in ("mcp.terminal", "persona.ask", "specialist.list", "memory"):
                with self.subTest(name=name):
                    self.assertTrue(orchestrator_module_allowed(name))

    def test_worker_underscore_spelling_blocked(self):
        with patch.dict(os.environ, _env("worker"), clear=False):
            self.assertFalse(orchestrator_module_allowed("specialist_delegate"))
            self.assertFalse(orchestrator_module_allowed("job_dispatch"))
            self.assertFalse(orchestrator_module_allowed("mission_create"))
            self.assertFalse(orchestrator_module_allowed("persona_send"))

    def test_worker_refusal_text(self):
        with patch.dict(os.environ, _env("worker"), clear=False):
            text = refusal_text("job.dispatch")
        self.assertTrue(text.startswith("refused: "), text)
        payload = json.loads(text[len("refused: ") :])
        self.assertEqual(payload["error"], "worker_tool_refused")
        self.assertEqual(payload["reason"], "a specialist does not hand out work")
        self.assertEqual(
            payload["action"],
            "finish your own brief, or end with what is missing; the lead decides who does it",
        )
        self.assertEqual(payload["tool"], "job.dispatch")

    def test_worker_execution_refuses_handout_tools(self):
        with patch.dict(os.environ, _env("worker"), clear=False):
            with patch("runner.cordis_tools.execute_job") as execute:
                outcome = run_cordis_tool(
                    "call_job", _call_job("job.dispatch", {"task": "do x"})
                )
        self.assertFalse(outcome.success, outcome.text)
        self.assertTrue(outcome.text.startswith("refused: "), outcome.text)
        payload = json.loads(outcome.text[len("refused: ") :])
        self.assertEqual(payload["error"], "worker_tool_refused")
        execute.assert_not_called()

    def test_worker_execution_allows_other_tools(self):
        with patch.dict(os.environ, _env("worker"), clear=False):
            with patch(
                "runner.cordis_tools.execute_job",
                return_value={"status": "SUCCESS", "exit_code": 0, "stdout": "ok", "stderr": ""},
            ) as execute:
                outcome = run_cordis_tool(
                    "call_job", _call_job("mcp.memory.search", {"query": "x"})
                )
        self.assertTrue(outcome.success, outcome.text)
        execute.assert_called_once()

    def test_worker_prompt_note(self):
        with patch.dict(os.environ, _env("worker"), clear=False):
            self.assertEqual(mode(), "worker")
            self.assertEqual(prompt_note(), WORKER_PROMPT_NOTE)
            self.assertIn("You are a specialist working on one brief", WORKER_PROMPT_NOTE)

    def test_preblocked_execution_name_false_for_lead_and_worker(self):
        from runner.orchestrator import preblocked_execution_name

        for value in ("lead", "worker"):
            with patch.dict(os.environ, _env(value), clear=False):
                self.assertFalse(preblocked_execution_name("mcp.terminal.run"))
                self.assertFalse(preblocked_execution_name("mcp.browser.open"))


class TestStrictUnchanged(unittest.TestCase):
    def test_strict_mode_and_note(self):
        for value in ("1", "true", "yes", "on"):
            with patch.dict(os.environ, _env(value), clear=False):
                with self.subTest(value=value):
                    self.assertEqual(mode(), "strict")
                    self.assertEqual(prompt_note(), ORCHESTRATOR_PROMPT_NOTE)

    def test_strict_still_filters_heavy_tools(self):
        with patch.dict(os.environ, _env("1"), clear=False):
            names = {row["name"] for row in filter_orchestrator_modules(_ROWS)}
        self.assertNotIn("mcp.terminal", names)
        self.assertIn("specialist.delegate", names)
        self.assertIn("job.dispatch", names)
        self.assertIn("mission.create", names)

    def test_unset_mode_empty_and_no_note(self):
        env = _env("0")
        env.pop("AGENTS_ORCHESTRATOR_MODE")
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("AGENTS_ORCHESTRATOR_MODE", None)
            self.assertEqual(mode(), "")
            self.assertEqual(prompt_note(), "")
            names = [row["name"] for row in filter_orchestrator_modules(_ROWS)]
            self.assertEqual(names, [row["name"] for row in _ROWS])


if __name__ == "__main__":
    unittest.main()
