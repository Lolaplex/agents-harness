"""Dispatcher seams for job.* and per-job persona.ask budgets."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host

from runner import job_tool, persona_tool


def _run(module, argv, env):
    out, err = io.StringIO(), io.StringIO()
    with patch.dict(os.environ, env, clear=True):
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = module.main(argv)
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class DispatcherCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.host = Host(dir=Path(self._tmp.name) / "host")
        self.ws = self.host.create("ws1", persona="default")
        for pid, role in (("ops", "specialist"), ("cos", "specialist")):
            pdir = self.ws.personas / pid
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "persona.json").write_text(
                json.dumps({"id": pid, "role": role}), encoding="utf-8"
            )
        self.env = {
            "AGENTS_HOST_DIR": str(self.host.dir),
            "AGENTS_WORKSPACE": "ws1",
            "AGENTS_PERSONA": "default",
            "AGENTS_DELEGATES_DIR": str(Path(self._tmp.name) / "delegates"),
        }


class TestJobDispatchHook(DispatcherCase):
    def test_dispatch_env_hands_job_to_external_dispatcher(self):
        captured = {}

        def fake_dispatch(template, specialist, task, workspace_id, **kwargs):
            captured.update(
                {
                    "template": template,
                    "specialist": specialist,
                    "task": task,
                    "workspace_id": workspace_id,
                    "kwargs": kwargs,
                }
            )
            return 0

        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="job-dispatcher --fast")
        with patch("runner.specialist_tool._dispatch_external", side_effect=fake_dispatch), patch(
            "runner.job_tool.delegate.spawn"
        ) as spawn, patch("runner.mission_tool.require_mission"):
            rc, _out_text, err = _run(
                job_tool,
                [
                    "dispatch",
                    "do the work",
                    "--specialist",
                    "ops",
                    "--workspace-id",
                    "ws1",
                    "--mission-id",
                    "mis_1",
                    "--title",
                    "Work",
                    "--provider",
                    "openai.default",
                    "--model",
                    "model-x",
                    "--reasoning",
                    "high",
                    "--workdir",
                    "src/pkg",
                ],
                env,
            )
        self.assertEqual(rc, 0, err)
        self.assertEqual(captured["template"], "job-dispatcher --fast")
        self.assertEqual(captured["specialist"], "ops")
        self.assertEqual(captured["task"], "do the work\nWorking directory: src/pkg")
        self.assertEqual(captured["workspace_id"], "ws1")
        self.assertEqual(
            captured["kwargs"],
            {
                "mission_id": "mis_1",
                "title": "Work",
                "provider": "openai.default",
                "model": "model-x",
                "reasoning": "high",
            },
        )
        spawn.assert_not_called()

    def test_dispatch_env_uses_unvalidated_helper_for_one_off_work(self):
        captured = {}

        def fake_dispatch(template, specialist, task, workspace_id, **kwargs):
            captured["specialist"] = specialist
            return 0

        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="job-dispatcher")
        with patch("runner.specialist_tool._dispatch_external", side_effect=fake_dispatch):
            rc, _out_text, err = _run(job_tool, ["dispatch", "one-off task"], env)
        self.assertEqual(rc, 0, err)
        self.assertEqual(captured["specialist"], "helper")

    def test_dispatch_env_still_validates_a_named_specialist(self):
        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="job-dispatcher")
        with patch("runner.specialist_tool._dispatch_external") as dispatch:
            rc, _out_text, err = _run(
                job_tool,
                ["dispatch", "task", "--specialist", "missing"],
                env,
            )
        self.assertNotEqual(rc, 0)
        self.assertIn("unknown specialist", err)
        dispatch.assert_not_called()

    def test_reasoning_reaches_the_delegate(self):
        captured = {}

        def fake_spawn(
            task,
            *,
            provider="",
            model="",
            persona="",
            workdir="",
            workspace_id="",
            extra_env=None,
            mission_id="",
            title="",
            reasoning="",
        ):
            captured.update({"task": task, "reasoning": reasoning, "kwargs": extra_env})
            return {"id": "dlg_fake", "session": "ses_dlg_fake", "state": "running"}

        with patch.object(job_tool.delegate, "spawn", fake_spawn):
            rc, out, err = _run(
                job_tool,
                ["dispatch", "think hard", "--reasoning", "max"],
                self.env,
            )
        self.assertEqual(rc, 0, err)
        self.assertEqual(captured["reasoning"], "max")
        self.assertEqual(json.loads(out)["job"], "dlg_fake")

class TestJobCommandSeam(DispatcherCase):
    def _completed(self, payload, returncode=0, stderr=""):
        return subprocess.CompletedProcess(
            args=[], returncode=returncode, stdout=json.dumps(payload), stderr=stderr
        )

    def test_status_list_and_cancel_proxy_external_json(self):
        cases = [
            (["status", "job_1"], ["jobctl", "--json", "status", "job_1"], {"ok": True, "state": "running"}),
            (["list"], ["jobctl", "--json", "list"], {"ok": True, "jobs": []}),
            (["cancel", "job_2"], ["jobctl", "--json", "cancel", "job_2"], {"ok": True, "state": "cancelled"}),
        ]
        env = dict(self.env, AGENTS_JOB_CMD="jobctl --json")
        for argv, expected_argv, payload in cases:
            with self.subTest(argv=argv):
                captured = {}

                def fake_run(cmd, **kwargs):
                    captured["argv"] = cmd
                    captured["kwargs"] = kwargs
                    return self._completed(payload)

                with patch("runner.job_tool.subprocess.run", side_effect=fake_run):
                    rc, out, err = _run(job_tool, argv, env)
                self.assertEqual(rc, 0, err)
                self.assertEqual(captured["argv"], expected_argv)
                self.assertEqual(captured["kwargs"]["timeout"], 30)
                self.assertFalse(captured["kwargs"].get("shell", False))
                self.assertEqual(out, json.dumps(payload))
                self.assertEqual(json.loads(out), payload)

    def test_job_cmd_nonzero_and_bad_json_are_loud_without_fallback(self):
        env = dict(self.env, AGENTS_JOB_CMD="jobctl")
        procs = [
            (subprocess.CompletedProcess([], 3, stdout="", stderr="boom"), "exited 3"),
            (subprocess.CompletedProcess([], 0, stdout="not json", stderr=""), "not one JSON object"),
            (subprocess.CompletedProcess([], 0, stdout="[1]", stderr=""), "not one JSON object"),
        ]
        for proc, needle in procs:
            with self.subTest(needle=needle), patch(
                "runner.job_tool.subprocess.run", return_value=proc
            ), patch.object(job_tool.delegate, "status") as fallback:
                rc, out, err = _run(job_tool, ["status", "job_1"], env)
            self.assertNotEqual(rc, 0)
            self.assertIn(needle, err)
            self.assertEqual(out.strip(), "")
            fallback.assert_not_called()

    def test_delegate_ids_bypass_job_cmd(self):
        env = dict(self.env, AGENTS_JOB_CMD="jobctl")
        with patch("runner.job_tool.subprocess.run", side_effect=AssertionError("external seam used")), patch.object(
            job_tool.delegate,
            "status",
            return_value={"id": "dlg_123", "state": "running"},
        ):
            rc, out, err = _run(job_tool, ["status", "dlg_123"], env)
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["job"]["job"], "dlg_123")

    def test_steer_refuses_external_job_ids_and_steers_delegate_ids(self):
        env = dict(self.env, AGENTS_JOB_CMD="jobctl")
        with patch.object(job_tool.delegate, "steer") as steer:
            rc, _out_text, err = _run(job_tool, ["steer", "job_1", "again"], env)
        self.assertNotEqual(rc, 0)
        self.assertIn(
            "use specialist.delegate with continue_task to give a finished job another round",
            err,
        )
        steer.assert_not_called()

        with patch.object(
            job_tool.delegate,
            "steer",
            return_value={"id": "dlg_123", "state": "running", "steered": True},
        ) as steer:
            rc, out, err = _run(job_tool, ["steer", "dlg_123", "adjust"], env)
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["job"]["steered"])
        steer.assert_called_once_with("dlg_123", "adjust", actor="orchestrator")


class TestPersonaAskJobBudget(DispatcherCase):
    def _fake_turn(self, captured):
        def fake_spawn(task, **kwargs):
            captured.append(
                {
                    "hop": os.environ.get("AGENTS_PERSONA_HOP"),
                    "max_hops": os.environ.get("AGENTS_PERSONA_MAX_HOPS"),
                }
            )
            return {"id": "dlg_ask"}

        return fake_spawn

    def test_job_ask_is_counted_and_spawned_turn_cannot_ask_on(self):
        captured = []
        state = {"state": "exited", "exit_code": 0, "stdout": "answer"}
        env = dict(self.env, AGENTS_JOB_TASK_ID="job:one/two")
        with patch.object(persona_tool.delegate, "bind_parent_session"), patch.object(
            persona_tool.delegate, "spawn", self._fake_turn(captured)
        ), patch.object(persona_tool.delegate, "result", return_value=state):
            rc, out, err = _run(persona_tool, ["ask", "cos", "what do you know?"], env)
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["reply"], "answer")
        self.assertEqual(captured, [{"hop": "1", "max_hops": "1"}])
        count_file = self.ws.dir / "run" / "asks" / "job_one_two"
        self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 1)

    def test_job_ask_limit_refuses_over_budget_before_spawning(self):
        captured = []
        state = {"state": "exited", "exit_code": 0, "stdout": "answer"}
        env = dict(
            self.env,
            AGENTS_JOB_TASK_ID="job limited",
            AGENTS_JOB_MAX_ASKS="2",
        )
        with patch.object(persona_tool.delegate, "bind_parent_session"), patch.object(
            persona_tool.delegate, "spawn", self._fake_turn(captured)
        ), patch.object(persona_tool.delegate, "result", return_value=state):
            for _ in range(2):
                rc, _out_text, err = _run(persona_tool, ["ask", "cos", "question"], env)
                self.assertEqual(rc, 0, err)
            rc, _out_text, err = _run(persona_tool, ["ask", "cos", "question"], env)
        self.assertNotEqual(rc, 0)
        self.assertIn(
            "this job has used its 2 questions; finish with what you know or report what is missing",
            err,
        )
        self.assertEqual(len(captured), 2)
        count_file = self.ws.dir / "run" / "asks" / "job_limited"
        self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
