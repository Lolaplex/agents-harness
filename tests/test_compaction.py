import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from runner.compaction import compact_mid_turn, estimate_tokens
from runner.delivery import SIDEBAND_PREFIX
from runner.loop import main as loop_main
from runner.providers import CompletionResult


def _call(call_id="c1", arguments='{"probe": true}'):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "call_job", "arguments": arguments},
    }


def _synthetic_rounds(rounds=120, size=1000):
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "build endless chat compaction"},
    ]
    for index in range(rounds):
        call_id = f"c{index}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    _call(call_id, json.dumps({"round": index}))
                ],
            }
        )
        body = (
            f"round {index} head\n"
            + ("x" * size)
            + f"\n<ref sha256:{index:064x}>"
        )
        if index == 0:
            body = "error: first probe failed\nverified path: runner/compaction.py\n" + body
        messages.append({"role": "tool", "tool_call_id": call_id, "content": body})
    return messages


def _sideband_events(err_text):
    events = []
    for line in err_text.splitlines():
        if line.startswith(SIDEBAND_PREFIX):
            events.append(json.loads(line[len(SIDEBAND_PREFIX):]))
    return events


class TestCompaction(unittest.TestCase):
    def test_below_soft_watermark_untouched(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "small request"},
        ]
        compacted, stats = compact_mid_turn(messages, context_window=128_000)
        self.assertIs(compacted, messages)
        self.assertIsNone(stats)

    def test_soft_watermark_compacts_old_outputs_preserves_refs_and_tail(self):
        window = 50_000
        messages = _synthetic_rounds(rounds=120, size=1000)
        before = estimate_tokens(messages)
        self.assertGreaterEqual(before, int(window * 0.68))
        self.assertLess(before, int(window * 0.82))

        compacted, stats = compact_mid_turn(messages, context_window=window)

        self.assertIsNotNone(stats)
        self.assertEqual(stats["tier"], 1)
        self.assertEqual(stats["messages_compacted"], 114)
        self.assertLess(stats["after_tokens"], int(window * 0.75))
        self.assertEqual(compacted[0], messages[0])
        self.assertEqual(compacted[1], messages[1])
        self.assertEqual(compacted[-12:], messages[-12:])
        self.assertEqual(len(stats["refs_preserved"]), 114)
        first_tool = compacted[3]["content"]
        self.assertIn("[compacted_tool_output:", first_tool)
        self.assertIn("<ref sha256:" + "0" * 64 + ">", first_tool)
        self.assertNotIn("x" * 900, first_tool)
        self.assertIn("x" * 900, compacted[-1]["content"])

    def test_hard_watermark_builds_working_state_and_keeps_tail(self):
        messages = _synthetic_rounds(rounds=120, size=1000)
        window = 40_000
        before = estimate_tokens(messages)
        self.assertGreaterEqual(before, int(window * 0.82))

        compacted, stats = compact_mid_turn(messages, context_window=window)

        self.assertIsNotNone(stats)
        self.assertEqual(stats["tier"], 2)
        self.assertEqual(compacted[0], messages[0])
        self.assertEqual(compacted[-12:], messages[-12:])
        self.assertEqual(len(compacted), 14)
        block = compacted[1]["content"]
        self.assertTrue(block.startswith("[Compacted Working State]"))
        self.assertIn("build endless chat compaction", block)
        self.assertIn("Verified Receipts/Paths:", block)
        self.assertIn("runner/compaction.py", block)
        self.assertIn("Errors/Decisions:", block)
        self.assertIn("first probe failed", block)
        self.assertIn("<ref sha256:" + "0" * 64 + ">", block)
        self.assertLess(stats["after_tokens"], int(stats["before_tokens"] * 0.25))
        self.assertEqual(stats["messages_compacted"], 229)

    def test_loop_emits_compaction_sideband_and_trace(self):
        class ToolThenAnswer:
            def __init__(self):
                self.seen = []

            def complete(self, req):
                self.seen.append(req)
                if len(self.seen) == 1:
                    return CompletionResult(text="", tool_calls=[_call()])
                return CompletionResult(text="done", tool_calls=None)

        def huge_tool_output(calls, **kwargs):
            return [
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": "tool observation\n" + ("y" * 20000) + '\n<ref digest="sha256:loopref"/>',
                }
                for call in calls
            ]

        provider = ToolThenAnswer()
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            env.update(
                {
                    "AGENTS_HOST_DIR": tmp,
                    "AGENTS_TRACES_DIR": str(Path(tmp) / "traces"),
                    "AGENTS_IDENTITY_PATH": str(Path(tmp) / "identity.json"),
                    "AGENTS_SKILLS_DIR": str(Path(tmp) / "skills"),
                    "AGENTS_CONTEXT_WINDOW": "6000",
                    "AGENTS_NO_UPDATE_CHECK": "1",
                }
            )
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch("runner.loop.get_provider", return_value=provider):
                    with patch("runner.loop._run_tool_calls", side_effect=huge_tool_output):
                        with redirect_stdout(out), redirect_stderr(err):
                            rc = loop_main(
                                [
                                    "--channel",
                                    "telegram",
                                    "--user",
                                    "compacttest",
                                    "--new-session",
                                    "--message",
                                    "run compaction probe",
                                    "--complete",
                                    "--provider",
                                    "fake",
                                    "--deliver",
                                    "buffered",
                                    "--turn-mode",
                                    "agent",
                                ]
                            )
            self.assertEqual(rc, 0, err.getvalue())
            self.assertIn("done", out.getvalue())
            events = _sideband_events(err.getvalue())
            compaction_events = [event for event in events if event.get("type") == "compaction"]
            self.assertTrue(compaction_events)
            self.assertIn(compaction_events[0]["tier"], (1, 2))
            self.assertGreaterEqual(len(provider.seen), 2)

            trace_rows = []
            for path in (Path(tmp) / "traces").glob("*.jsonl"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    try:
                        trace_rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            compaction_rows = [row for row in trace_rows if row.get("type") == "compaction"]
            self.assertTrue(compaction_rows)
            metadata = compaction_rows[0].get("metadata") or {}
            self.assertEqual(metadata.get("type"), "compaction")
            self.assertIn("before_tokens", metadata)
            self.assertIn("after_tokens", metadata)
            self.assertIn("summary", metadata)


if __name__ == "__main__":
    unittest.main()
