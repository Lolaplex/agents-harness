"""Tests for the channel-agnostic schedule failure hook."""

from __future__ import annotations

from contextlib import redirect_stderr
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from agents_workspace import Workspace

from runner.schedule import (
    add_schedule,
    list_dynamic_schedules,
    register_failure_handler,
    register_routine_handler,
    tick,
    wait_for_background_ticks,
)


class TestScheduleFailureHook(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_schedule_failure_hook_")
        self.old_schedules_dir = os.environ.get("AGENTS_SCHEDULES_DIR")
        self.old_failure_cmd = os.environ.get("AGENTS_SCHEDULE_FAILURE_CMD")
        os.environ["AGENTS_SCHEDULES_DIR"] = self.temp_dir
        os.environ.pop("AGENTS_SCHEDULE_FAILURE_CMD", None)

    def tearDown(self):
        wait_for_background_ticks()
        register_failure_handler(None)
        register_routine_handler(None)
        if self.old_schedules_dir is not None:
            os.environ["AGENTS_SCHEDULES_DIR"] = self.old_schedules_dir
        else:
            os.environ.pop("AGENTS_SCHEDULES_DIR", None)
        if self.old_failure_cmd is not None:
            os.environ["AGENTS_SCHEDULE_FAILURE_CMD"] = self.old_failure_cmd
        else:
            os.environ.pop("AGENTS_SCHEDULE_FAILURE_CMD", None)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _add_failing_one_shot(self, name: str = "boom") -> None:
        add_schedule(
            name=name,
            at="2026-09-05T11:59:00Z",
            verb='python -c "import sys; print(\'hookerr\', file=sys.stderr); sys.exit(3)"',
            one_shot=True,
        )

    def _tick_due(self):
        return tick(base_time=datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc))

    def test_failed_shell_job_invokes_three_arg_handler(self):
        seen = []

        def failure_handler(schedule, result, ws):
            seen.append((schedule, result, ws))

        register_failure_handler(failure_handler)
        self._add_failing_one_shot()

        err = io.StringIO()
        with redirect_stderr(err):
            fired = self._tick_due()

        self.assertEqual(fired[0]["result"]["status"], "FAILED")
        self.assertEqual(len(seen), 1)
        schedule, result, ws = seen[0]
        self.assertEqual(schedule["name"], "boom")
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["exit_code"], 3)
        self.assertIn("hookerr", result["stderr_tail"])
        self.assertEqual(Path(ws.schedules), Path(self.temp_dir))

    def test_error_routine_invokes_two_arg_handler(self):
        seen = []

        def routine_handler(_job):
            return {
                "status": "ERROR",
                "job": "digest",
                "exit_code": -1,
                "stdout_tail": "",
                "stderr_tail": "routine exploded",
            }

        def failure_handler(schedule, result):
            seen.append((schedule, result))

        register_routine_handler(routine_handler)
        register_failure_handler(failure_handler)
        add_schedule(
            name="digest",
            cron="0 8 * * *",
            prompt="check mail",
            user="42",
            timezone_name="UTC",
        )

        with redirect_stderr(io.StringIO()):
            fired = tick(base_time=datetime(2026, 9, 5, 8, 0, tzinfo=timezone.utc))

        self.assertEqual(fired[0]["result"]["status"], "ERROR")
        self.assertEqual(len(seen), 1)
        schedule, result = seen[0]
        self.assertEqual(schedule["name"], "digest")
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["stderr_tail"], "routine exploded")

    def test_success_and_skipped_do_not_invoke_handler(self):
        seen = []

        def failure_handler(*_args):
            seen.append(True)

        def routine_handler(_job):
            return {"status": "SKIPPED", "job": "skipme", "exit_code": 0}

        register_failure_handler(failure_handler)
        register_routine_handler(routine_handler)
        add_schedule(
            name="ok",
            cron="0 8 * * *",
            verb='python -c "print(\'ok\')"',
            timezone_name="UTC",
        )
        add_schedule(
            name="skipme",
            cron="0 8 * * *",
            prompt="nothing to do",
            user="42",
            timezone_name="UTC",
        )

        fired = tick(base_time=datetime(2026, 9, 5, 8, 0, tzinfo=timezone.utc))

        self.assertEqual({row["result"]["status"] for row in fired}, {"SUCCESS", "SKIPPED"})
        self.assertEqual(seen, [])

    def test_handler_exception_does_not_break_finalize(self):
        def failure_handler(*_args):
            raise RuntimeError("hook exploded")

        register_failure_handler(failure_handler)
        self._add_failing_one_shot("boompy")

        err = io.StringIO()
        with redirect_stderr(err):
            fired = self._tick_due()

        self.assertEqual(fired[0]["result"]["status"], "FAILED")
        self.assertEqual(list_dynamic_schedules(), [])
        state = json.loads((Path(self.temp_dir) / "tick-state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["jobs"]["boompy"]["last_result"]["status"], "FAILED")
        self.assertIn("hook exploded", err.getvalue())
        self.assertEqual(self._tick_due(), [])

    def test_env_command_fallback_receives_failure_context(self):
        output = Path(self.temp_dir) / "failure-env.json"
        script = Path(self.temp_dir) / "capture_failure.py"
        script.write_text(
            "import json, os, sys\n"
            "keys = [\n"
            "    'AGENTS_FAILURE_SCHEDULE',\n"
            "    'AGENTS_FAILURE_STATUS',\n"
            "    'AGENTS_FAILURE_EXIT_CODE',\n"
            "    'AGENTS_FAILURE_STDERR',\n"
            "    'AGENTS_FAILURE_WORKSPACE',\n"
            "]\n"
            "with open(sys.argv[1], 'w', encoding='utf-8') as handle:\n"
            "    json.dump({key: os.environ.get(key, '') for key in keys}, handle)\n",
            encoding="utf-8",
        )
        cmd = f'"{sys.executable}" "{script}" "{output}"'
        os.environ["AGENTS_SCHEDULE_FAILURE_CMD"] = cmd
        self._add_failing_one_shot("envboom")

        with redirect_stderr(io.StringIO()):
            fired = self._tick_due()

        self.assertEqual(fired[0]["result"]["status"], "FAILED")
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["AGENTS_FAILURE_SCHEDULE"], "envboom")
        self.assertEqual(payload["AGENTS_FAILURE_STATUS"], "FAILED")
        self.assertEqual(payload["AGENTS_FAILURE_EXIT_CODE"], "3")
        self.assertIn("hookerr", payload["AGENTS_FAILURE_STDERR"])
        self.assertEqual(payload["AGENTS_FAILURE_WORKSPACE"], Workspace.from_env().id)

    def test_python_handler_supersedes_env_command(self):
        output = Path(self.temp_dir) / "should-not-exist"
        script = Path(self.temp_dir) / "write_marker.py"
        script.write_text(
            "import sys\n"
            "open(sys.argv[1], 'w', encoding='utf-8').write('ran')\n",
            encoding="utf-8",
        )
        os.environ["AGENTS_SCHEDULE_FAILURE_CMD"] = f'"{sys.executable}" "{script}" "{output}"'
        seen = []
        register_failure_handler(lambda schedule, result, ws: seen.append(schedule["name"]))
        self._add_failing_one_shot("handlerwins")

        with redirect_stderr(io.StringIO()):
            self._tick_due()

        self.assertEqual(seen, ["handlerwins"])
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
