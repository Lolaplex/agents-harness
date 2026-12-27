"""Wave 13A: pure smalltalk stays fast after tool-active history."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import runner.loop as loop_module
from runner.loop import _record_tool, main as loop_main
from runner.router import classify_turn, is_pure_conversational


class TestPureConversationalRouter(unittest.TestCase):
    def test_pure_greetings_thanks_and_acknowledgements_stay_fast_after_tool_history(self):
        prompts = ["Hi", "Hello", "Hey", "Danke", "Danke!", "Ok danke", "Alles klar", "Moin"]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(is_pure_conversational(prompt))
                self.assertEqual(
                    classify_turn(prompt, mode="auto", history_has_tools=True),
                    "fast",
                )

    def test_ambiguous_short_followup_after_tool_history_stays_agent(self):
        for prompt in ["why did it fail?", "und jetzt?"]:
            with self.subTest(prompt=prompt):
                self.assertFalse(is_pure_conversational(prompt))
                self.assertEqual(
                    classify_turn(prompt, mode="auto", history_has_tools=True),
                    "agent",
                )

    def test_pure_conversational_attachment_stays_agent(self):
        self.assertTrue(is_pure_conversational("Hi"))
        self.assertEqual(
            classify_turn("Hi", mode="auto", has_attachments=True),
            "agent",
        )

    def test_action_prompt_is_agent_without_tool_history(self):
        self.assertEqual(
            classify_turn("read README.md", mode="auto", history_has_tools=False),
            "agent",
        )

    def test_pure_conversational_helper_shape(self):
        self.assertFalse(is_pure_conversational(""))
        self.assertFalse(is_pure_conversational("hi\nok\nyes"))
        self.assertFalse(is_pure_conversational("h" * 141))
        self.assertFalse(is_pure_conversational("read README.md"))
        self.assertTrue(is_pure_conversational("hi there"))


class TestLoopPureConversationalHistorySkip(unittest.TestCase):
    def _env(self, root: Path) -> dict[str, str]:
        return {
            "AGENTS_HOST_DIR": str(root / "host"),
            "AGENTS_IDENTITY_PATH": str(root / "identity.json"),
            "AGENTS_TRACES_DIR": str(root / "traces"),
            "AGENTS_NO_UPDATE_CHECK": "1",
            "AGENTS_PROJECT_CONTEXT": "0",
            "AGENTS_MEMORY_RULES": "0",
            "AGENTS_CORDIS_EXPOSE": "0",
            "AGENTS_WORKSPACE": "",
        }

    def test_pure_conversational_auto_turn_skips_tool_history_scan(self):
        session_id = "ses_w13a_smalltalk"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, self._env(root), clear=False):
                _record_tool(session_id, "call_job", {"name": "noop"}, {"ok": True})
                from agents_traces.store import TraceStore

                self.assertTrue(
                    any(
                        event.type == "tool_call"
                        for event in TraceStore().get_events_for_session(session_id)
                    )
                )

                real_session_events = loop_module._session_events
                out, err = io.StringIO(), io.StringIO()
                with patch("runner.loop._session_events", wraps=real_session_events) as scan_mock, patch(
                    "runner.loop._history_has_tools",
                    side_effect=AssertionError("tool history scanned"),
                ), redirect_stdout(out), redirect_stderr(err):
                    rc = loop_main(
                        [
                            "--channel",
                            "telegram",
                            "--user",
                            "w13a",
                            "--session",
                            session_id,
                            "--message",
                            "Hi",
                            "--assemble-only",
                        ]
                    )

                self.assertEqual(rc, 0, err.getvalue())
                scan_mock.assert_not_called()
                payload = json.loads(out.getvalue())
                self.assertEqual(payload["turn_tier"], "fast")

    def test_ambiguous_fast_candidate_still_scans_tool_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            events = [SimpleNamespace(type="tool_call", result="")]
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, self._env(root), clear=False), patch(
                "runner.loop._session_events", return_value=events
            ) as scan_mock, patch(
                "runner.loop._history_has_tools", return_value=True
            ) as history_mock, redirect_stdout(out), redirect_stderr(err):
                rc = loop_main(
                    [
                        "--channel",
                        "telegram",
                        "--user",
                        "w13a",
                        "--new-session",
                        "--message",
                        "why did it fail?",
                        "--assemble-only",
                    ]
                )

            self.assertEqual(rc, 0, err.getvalue())
            scan_mock.assert_called_once()
            history_mock.assert_called_once()
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["turn_tier"], "agent")


if __name__ == "__main__":
    unittest.main()
