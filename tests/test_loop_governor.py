import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from runner.delivery import SIDEBAND_PREFIX
from runner.loop import main as loop_main
from runner.loop_governor import LoopGovernor
from runner.providers import CompletionResult


def _call(name="probe", args=None, call_id="c1"):
    return {
        "id": call_id,
        "name": name,
        "arguments": json.dumps(args or {}),
    }


def _tool_msg(content, call_id="c1"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _snapshot(req):
    return {
        "tools": req.tools,
        "messages": [dict(m) for m in req.messages],
    }


def _sideband_events(err_text):
    events = []
    for line in err_text.splitlines():
        if line.startswith(SIDEBAND_PREFIX):
            events.append(json.loads(line[len(SIDEBAND_PREFIX):]))
    return events


class TestLoopGovernor(unittest.TestCase):
    def test_productive_70_round_run_extends_and_checkpoints(self):
        class ProductiveProvider:
            def __init__(self):
                self.seen = []
                self.tool_rounds = 0

            def complete(self, req):
                self.seen.append(_snapshot(req))
                if req.tools is None:
                    return CompletionResult(text="forced synthesis", tool_calls=None)
                if self.tool_rounds >= 70:
                    return CompletionResult(text="finished after 70 productive rounds", tool_calls=None)
                self.tool_rounds += 1
                return CompletionResult(
                    text="",
                    tool_calls=[
                        _call(
                            args={"round": self.tool_rounds},
                            call_id=f"c{self.tool_rounds}",
                        )
                    ],
                )

        def distinct_tool_output(calls, **kwargs):
            out = []
            for call in calls:
                args = json.loads(call["arguments"])
                out.append(_tool_msg(f"observation {args['round']}", call["id"]))
            return out

        provider = ProductiveProvider()
        rc, out, err, tool_rounds = self._run_loop(
            provider,
            distinct_tool_output,
            extra_args=["--turn-mode", "agent"],
        )

        self.assertEqual(rc, 0, err)
        self.assertIn("finished after 70 productive rounds", out)
        self.assertEqual(tool_rounds, 70)
        checkpoints = [ev for ev in _sideband_events(err) if ev.get("type") == "checkpoint"]
        self.assertEqual([ev["round"] for ev in checkpoints], [30, 60])
        self.assertTrue(all(ev["status"] == "extending" for ev in checkpoints))
        self.assertTrue(all(req["tools"] is not None for req in provider.seen))

    def test_spin_nudges_with_tools_enabled_then_stops_stall(self):
        class SpinProvider:
            def __init__(self):
                self.seen = []

            def complete(self, req):
                self.seen.append(_snapshot(req))
                if req.tools is None:
                    return CompletionResult(text="stall synthesis", tool_calls=None)
                return CompletionResult(text="", tool_calls=[_call(args={"same": True})])

        def repeated_error(calls, **kwargs):
            return [_tool_msg("error: snapshot unavailable", call["id"]) for call in calls]

        provider = SpinProvider()
        rc, out, err, tool_rounds = self._run_loop(provider, repeated_error, extra_args=["--turn-mode", "agent"])

        self.assertEqual(rc, 0, err)
        self.assertEqual(tool_rounds, 4)
        self.assertIn("stall synthesis", out)
        nudged = [
            req
            for req in provider.seen
            if any("Tool rounds are repeating without progress" in str(m.get("content") or "") for m in req["messages"])
        ]
        self.assertTrue(nudged)
        self.assertIsNotNone(nudged[0]["tools"])
        self.assertIsNone(provider.seen[-1]["tools"])
        self.assertTrue(
            any(
                "stalled" in str(m.get("content") or "").lower()
                for m in provider.seen[-1]["messages"]
            )
        )

    def test_recovery_after_nudge_resets_stall(self):
        governor = LoopGovernor(mode="agent")
        repeated = _call(args={"same": True})
        governor.record_round([repeated], [_tool_msg("error: same failure")])
        decision = governor.record_round([repeated], [_tool_msg("error: same failure")])
        self.assertEqual(decision.action, "nudge")
        self.assertEqual(governor.stall_score, 2)

        recovery = governor.record_round(
            [_call(args={"same": False}, call_id="c2")],
            [_tool_msg("new distinct output", "c2")],
        )
        self.assertEqual(recovery.action, "continue")
        self.assertEqual(governor.stall_score, 0)
        self.assertEqual(governor.consecutive_error_rounds, 0)

    def test_explicit_max_tool_rounds_three_is_strict(self):
        class EndlessProvider:
            def __init__(self):
                self.seen = []
                self.tool_rounds = 0

            def complete(self, req):
                self.seen.append(_snapshot(req))
                if req.tools is None:
                    return CompletionResult(text="capped synthesis", tool_calls=None)
                self.tool_rounds += 1
                return CompletionResult(
                    text="",
                    tool_calls=[_call(args={"round": self.tool_rounds}, call_id=f"c{self.tool_rounds}")],
                )

        def distinct_tool_output(calls, **kwargs):
            out = []
            for call in calls:
                args = json.loads(call["arguments"])
                out.append(_tool_msg(f"observation {args['round']}", call["id"]))
            return out

        provider = EndlessProvider()
        rc, out, err, tool_rounds = self._run_loop(
            provider,
            distinct_tool_output,
            extra_args=["--max-tool-rounds", "3", "--turn-mode", "agent"],
        )

        self.assertEqual(rc, 0, err)
        self.assertEqual(tool_rounds, 3)
        self.assertIn("capped synthesis", out)
        self.assertIsNone(provider.seen[-1]["tools"])
        self.assertTrue(
            any(
                "explicit max tool rounds reached (3)" in str(m.get("content") or "")
                for m in provider.seen[-1]["messages"]
            )
        )

    def test_consecutive_error_circuit_breaker(self):
        governor = LoopGovernor(mode="agent")
        decision = None
        for index in range(6):
            decision = governor.record_round(
                [_call(args={"round": index}, call_id=f"e{index}")],
                [_tool_msg(f"error: distinct failure {index}", f"e{index}")],
            )
        self.assertIsNotNone(decision)
        self.assertEqual(decision.action, "stop_stall")
        self.assertIn("consecutive error", decision.stop_reason or "")
        self.assertEqual(governor.consecutive_error_rounds, 6)

    def _run_loop(self, provider, tool_impl, extra_args=None):
        env = dict(os.environ)
        env.pop("AGENTS_MAX_TOOL_ROUNDS", None)
        env.pop("AGENTS_UNBOUNDED", None)
        with tempfile.TemporaryDirectory() as tmp:
            env.update(
                {
                    "AGENTS_HOST_DIR": tmp,
                    "AGENTS_TRACES_DIR": str(Path(tmp) / "traces"),
                    "AGENTS_IDENTITY_PATH": str(Path(tmp) / "identity.json"),
                    "AGENTS_SKILLS_DIR": str(Path(tmp) / "skills"),
                }
            )
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch("runner.loop.get_provider", return_value=provider):
                    with patch("runner.loop._run_tool_calls", side_effect=tool_impl) as run_tool:
                        with redirect_stdout(out), redirect_stderr(err):
                            rc = loop_main(
                                [
                                    "--channel",
                                    "telegram",
                                    "--user",
                                    "governortest",
                                    "--new-session",
                                    "--message",
                                    "run the governor probe",
                                    "--complete",
                                    "--provider",
                                    "fake",
                                    "--deliver",
                                    "buffered",
                                ]
                                + list(extra_args or [])
                            )
        return rc, out.getvalue(), err.getvalue(), run_tool.call_count


if __name__ == "__main__":
    unittest.main()
