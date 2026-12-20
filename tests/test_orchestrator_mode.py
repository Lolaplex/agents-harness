"""AGENTS_ORCHESTRATOR_MODE hard control-plane/execution-plane split."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host

from runner import mission_tool, session_gate, specialist_tool
from runner.cordis_tools import run_cordis_tool
from runner.orchestrator import filter_orchestrator_modules, orchestrator_module_allowed


def _call_job(name: str, arguments: dict | None = None) -> dict:
    return {"function": {"arguments": {"name": name, "arguments": arguments or {}}}}


def _direct(tool: str, arguments: dict | None = None) -> dict:
    return {"function": {"arguments": arguments or {}}}


def _success_record() -> dict:
    return {"status": "SUCCESS", "exit_code": 0, "stdout": "ok", "stderr": ""}


def _env(mode: str) -> dict[str, str]:
    return {
        "AGENTS_ORCHESTRATOR_MODE": mode,
        "AGENTS_APPROVAL_MODE": "off",
        "AGENTS_APPROVAL_CMD": "",
        "AGENTS_SESSION_BIND_CMD": "",
        "AGENTS_TOOLSET": "",
    }


class TestOrchestratorRefusals(unittest.TestCase):
    def setUp(self) -> None:
        session_gate._reset_for_tests()

    def tearDown(self) -> None:
        session_gate._reset_for_tests()

    def test_heavy_execution_tools_refuse_loudly_with_offload_guidance(self):
        cases = [
            ("mcp.terminal.run", {"argv": ["python", "--version"]}),
            ("mcp.terminal.edit", {"path": "x.txt", "old": "a", "new": "b"}),
            ("mcp.terminal.write", {"path": "x.txt", "content": "x"}),
            ("mcp.browser.open", {"url": "https://example.test"}),
            ("mcp.browser", {"command": "open", "url": "https://example.test"}),
        ]
        with patch.dict(os.environ, _env("1"), clear=False):
            for name, arguments in cases:
                with self.subTest(name=name):
                    with patch("runner.cordis_tools.execute_job") as execute:
                        outcome = run_cordis_tool("call_job", _call_job(name, arguments))
                    self.assertFalse(outcome.success, outcome.text)
                    self.assertTrue(outcome.text.startswith("refused: "), outcome.text)
                    payload = json.loads(outcome.text[len("refused: ") :])
                    self.assertEqual(payload["error"], "orchestrator_tool_refused")
                    self.assertIn("dispatch a specialist job", payload["action"])
                    self.assertIn("specialist.delegate", payload["dispatch_tools"])
                    self.assertIn("job.dispatch", payload["dispatch_tools"])
                    execute.assert_not_called()

    def test_orchestrator_catalog_hides_heavy_tools_but_keeps_fast_control_plane(self):
        rows = [
            {"name": "mcp.terminal"},
            {"name": "mcp.terminal.run"},
            {"name": "mcp.browser"},
            {"name": "mcp.browser.open"},
            {"name": "mcp.browser.search"},
            {"name": "mcp.agents-browser.browser_open"},
            {"name": "mcp.agents-browser.browser_search"},
            {"name": "git"},
            {"name": "mcp.fs.read"},
            {"name": "mcp.memory.search"},
            {"name": "mission.list"},
            {"name": "specialist.delegate"},
            {"name": "job.status"},
            {"name": "persona.list"},
            {"name": "persona.inbox"},
            {"name": "mcp.calendar.list"},
        ]
        with patch.dict(os.environ, _env("1"), clear=False):
            names = {row["name"] for row in filter_orchestrator_modules(rows)}
        self.assertEqual(
            names,
            {
                "mcp.browser.search",
                "mcp.agents-browser.browser_search",
                "mcp.memory.search",
                "mission.list",
                "specialist.delegate",
                "job.status",
                "persona.list",
                "persona.inbox",
                "mcp.calendar.list",
            },
        )

    def test_list_catalog_applies_orchestrator_filter(self):
        with patch.dict(os.environ, _env("1"), clear=False):
            terminal = run_cordis_tool(
                "list_catalog", _direct("list_catalog", {"query": "mcp.terminal"})
            )
            browser = run_cordis_tool(
                "list_catalog", _direct("list_catalog", {"query": "mcp.browser"})
            )
        self.assertNotIn("mcp.terminal", terminal.text)
        self.assertNotIn("mcp.browser\t", browser.text)
        self.assertNotIn("mcp.browser.open", browser.text)

    def test_fast_browser_search_predicate_stays_allowed(self):
        with patch.dict(os.environ, _env("1"), clear=False):
            self.assertTrue(orchestrator_module_allowed("mcp.browser.search"))
            self.assertTrue(orchestrator_module_allowed("mcp.agents-browser.browser_search"))
            self.assertTrue(orchestrator_module_allowed("mcp.browser", {"command": "search"}))
            self.assertFalse(orchestrator_module_allowed("mcp.browser", {"command": "open"}))

    def test_load_schema_itself_stays_available_in_orchestrator_mode(self):
        with patch.dict(os.environ, _env("1"), clear=False):
            outcome = run_cordis_tool(
                "load_schema", _direct("load_schema", {"name": "mcp.terminal.run"})
            )
        self.assertTrue(outcome.success, outcome.text)
        self.assertIn('"name": "mcp.terminal.run"', outcome.text)


class TestOrchestratorAllowedTools(unittest.TestCase):
    def setUp(self) -> None:
        session_gate._reset_for_tests()

    def tearDown(self) -> None:
        session_gate._reset_for_tests()

    def _run_allowed(self, name: str, arguments: dict):
        with patch.dict(os.environ, _env("1"), clear=False):
            with patch(
                "runner.cordis_tools.execute_job", return_value=_success_record()
            ) as execute:
                outcome = run_cordis_tool("call_job", _call_job(name, arguments))
        self.assertTrue(outcome.success, outcome.text)
        execute.assert_called_once()
        return execute

    def test_control_plane_tools_execute_inline_in_orchestrator_mode(self):
        cases = [
            ("specialist.delegate", {"specialist": "ops", "task_brief": "do x"}),
            ("specialist.spawn", {"slug": "ops", "role_prompt": "Operate."}),
            ("specialist.configure", {"slug": "ops", "name": "Ops"}),
            ("mission.create", {"title": "Ship it", "goal": "done"}),
            ("mission.list", {}),
            ("mission.assign", {"mission_id": "mis_x", "specialist": "ops"}),
            ("job.dispatch", {"task": "do x", "specialist": "ops"}),
            ("job.status", {"job_id": "dlg_x"}),
            ("job.list", {}),
            ("mcp.memory.search", {"query": "mission"}),
        ]
        for name, arguments in cases:
            with self.subTest(name=name):
                self._run_allowed(name, arguments)

    def test_mode_zero_terminal_run_executes_with_normal_argv(self):
        with patch.dict(os.environ, _env("0"), clear=False):
            with patch(
                "runner.cordis_tools.execute_job", return_value=_success_record()
            ) as execute:
                outcome = run_cordis_tool(
                    "call_job",
                    _call_job("mcp.terminal.run", {"argv": ["python", "--version"]}),
                )
        self.assertTrue(outcome.success, outcome.text)
        execute.assert_called_once()
        self.assertEqual(
            execute.call_args.kwargs["extra_argv"],
            ["run", "--", "python", "--version"],
        )

    def test_mode_unset_terminal_run_executes_with_normal_argv(self):
        env = _env("0")
        env.pop("AGENTS_ORCHESTRATOR_MODE")
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("AGENTS_ORCHESTRATOR_MODE", None)
            with patch(
                "runner.cordis_tools.execute_job", return_value=_success_record()
            ) as execute:
                outcome = run_cordis_tool(
                    "call_job",
                    _call_job("mcp.terminal.run", {"argv": ["python", "--version"]}),
                )
        self.assertTrue(outcome.success, outcome.text)
        self.assertEqual(
            execute.call_args.kwargs["extra_argv"],
            ["run", "--", "python", "--version"],
        )


def _capture_main(fn, argv, env):
    import io
    from contextlib import redirect_stderr, redirect_stdout

    out, err = io.StringIO(), io.StringIO()
    with patch.dict(os.environ, env, clear=False):
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = fn(argv)
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class TestSpecialistMissionParity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.host = Host(dir=Path(self._tmp.name) / "host")
        self.ws = self.host.create("ws1", persona="default")
        self.env = {
            "AGENTS_HOST_DIR": str(self.host.dir),
            "AGENTS_WORKSPACE": "ws1",
            "AGENTS_PERSONA": "default",
        }

    def test_specialist_configure_updates_workspace_manifest(self):
        rc, out, err = _capture_main(
            specialist_tool.main, ["spawn", "ops", "Operate things."], self.env
        )
        self.assertEqual(rc, 0, err)
        rc, out, err = _capture_main(
            specialist_tool.main,
            ["configure", "ops", "--role-prompt", "Operate better.", "--name", "Ops"],
            self.env,
        )
        self.assertEqual(rc, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        manifest = json.loads(
            (self.ws.personas / "ops" / "persona.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["system_append"], "Operate better.")
        self.assertEqual(manifest["name"], "Ops")

    def test_mission_create_list_and_assign_roundtrip(self):
        rc, out, err = _capture_main(
            specialist_tool.main, ["spawn", "ops", "Operate things."], self.env
        )
        self.assertEqual(rc, 0, err)
        rc, out, err = _capture_main(
            mission_tool.main,
            ["create", "Ship ORCH-2", "--goal", "orchestrator parity"],
            self.env,
        )
        self.assertEqual(rc, 0, err)
        created = json.loads(out)
        self.assertTrue(created["ok"])
        mission_id = created["id"]

        rc, out, err = _capture_main(mission_tool.main, ["list"], self.env)
        self.assertEqual(rc, 0, err)
        rows = json.loads(out)["missions"]
        self.assertIn(mission_id, {row["id"] for row in rows})

        rc, out, err = _capture_main(
            mission_tool.main, ["assign", mission_id, "ops"], self.env
        )
        self.assertEqual(rc, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        participants = payload.get("mission", {}).get("participants") or payload.get(
            "participants", []
        )
        self.assertIn("ops", json.dumps(participants))


if __name__ == "__main__":
    unittest.main()
