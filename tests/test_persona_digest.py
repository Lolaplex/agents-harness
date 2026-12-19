"""P1-C4: symmetrical opt-in cross-persona digest."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host
from agents_workspace.inbox import create_task

from runner.loop import build_payload
from runner.persona_digest import build_cross_persona_digest, eligible_digest_peers


class TestCrossPersonaDigest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.host = Host(dir=Path(self._tmp.name) / "host")
        self.ws = self.host.create("ws1")

    def _persona(self, pid, **fields):
        pdir = self.ws.personas / pid
        pdir.mkdir(parents=True, exist_ok=True)
        row = {"id": pid}
        row.update(fields)
        (pdir / "persona.json").write_text(json.dumps(row), encoding="utf-8")

    def test_default_off(self):
        self._persona("alpha")
        self._persona("beta")
        self.assertEqual(eligible_digest_peers(self.ws, "alpha"), [])
        self.assertEqual(build_cross_persona_digest(self.ws, "alpha"), "")
        self.assertEqual(build_cross_persona_digest(self.ws, "beta"), "")

    def test_asymmetric_opt_in_is_closed_both_ways(self):
        self._persona("alpha", cross_persona_digest=True)
        self._persona("beta", cross_persona_digest=False)
        self.assertEqual(build_cross_persona_digest(self.ws, "alpha"), "")
        self.assertEqual(build_cross_persona_digest(self.ws, "beta"), "")

    def test_symmetrical_opt_in_shares_bounded_workspace_summaries(self):
        self._persona("alpha", cross_persona_digest=True)
        self._persona("beta", cross_persona_digest=True)
        create_task(self.ws, "alpha", "alpha inbox visible", reply_summary="alpha status summary")
        create_task(self.ws, "beta", "beta inbox visible", reply_summary="beta status summary")
        self.ws.traces.mkdir(parents=True, exist_ok=True)
        trace_event = {
            "type": "message",
            "metadata": {
                "role": "assistant",
                "persona": "beta",
                "workspace": self.ws.id,
                "content": "beta trace summary",
            },
        }
        (self.ws.traces / "2026-12-19.jsonl").write_text(
            json.dumps(trace_event) + "\n", encoding="utf-8"
        )

        alpha_view = build_cross_persona_digest(self.ws, "alpha")
        beta_view = build_cross_persona_digest(self.ws, "beta")

        self.assertIn('<peer_persona_digest scope="workspace" symmetrical_opt_in="true">', alpha_view)
        self.assertIn('id="beta"', alpha_view)
        self.assertIn("beta status summary", alpha_view)
        self.assertIn("beta trace summary", alpha_view)
        self.assertNotIn("alpha status summary", alpha_view)
        self.assertIn('id="alpha"', beta_view)
        self.assertIn("alpha status summary", beta_view)
        self.assertTrue(alpha_view.endswith("</peer_persona_digest>"))

    def test_allow_peers_restriction_blocks_excluded_peer(self):
        self._persona("alpha", cross_persona_digest=True)
        self._persona("beta", cross_persona_digest=True, allow_peers=["gamma"])
        self.assertEqual(eligible_digest_peers(self.ws, "alpha"), [])
        self.assertEqual(eligible_digest_peers(self.ws, "beta"), [])
        self.assertEqual(build_cross_persona_digest(self.ws, "alpha"), "")
        self.assertEqual(build_cross_persona_digest(self.ws, "beta"), "")

    def test_max_chars_per_peer_bounds_rendered_summary(self):
        self._persona("alpha", cross_persona_digest=True)
        self._persona("beta", cross_persona_digest=True)
        create_task(self.ws, "beta", "x" * 200)

        digest = build_cross_persona_digest(self.ws, "alpha", max_chars_per_peer=40)
        match = re.search(r'<peer id="beta"[^>]*>(.*?)</peer>', digest, re.DOTALL)

        self.assertIsNotNone(match)
        assert match is not None
        self.assertLessEqual(len(match.group(1)), 40)
        self.assertTrue(match.group(1).endswith("…"))

    def test_loop_prompt_includes_digest_for_selected_persona(self):
        self._persona("alpha", cross_persona_digest=True)
        self._persona("beta", cross_persona_digest=True)
        create_task(self.ws, "beta", "beta loop visible")
        with patch("runner.loop._assemble", lambda *args, **kwargs: []), patch(
            "runner.loop.memory_rules_prompt_block", return_value=""
        ), patch("runner.loop.recall_prompt_line", return_value=""), patch(
            "runner.loop.recall_message", return_value=""
        ):
            messages = build_payload(
                "ses_digest",
                "hello",
                include_clock=False,
                turn_tier="fast",
                workspace=self.ws,
                persona_id="alpha",
            )
        blob = "\n".join(str(message.get("content") or "") for message in messages)
        self.assertIn('<peer_persona_digest scope="workspace" symmetrical_opt_in="true">', blob)
        self.assertIn("beta loop visible", blob)


if __name__ == "__main__":
    unittest.main()
