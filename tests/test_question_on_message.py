"""The clarify payload is durable metadata on the final assistant message."""

import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_traces.chat_events import record_chat_message
from runner.loop import _record


QUESTION = {"question": "Which repo?", "options": ["harness", "traces"]}


def _stored_message(session: str):
    from agents_traces.store import TraceStore

    events = [e for e in TraceStore().get_events_for_session(session) if e.type == "message"]
    assert len(events) == 1
    return events[0]


class TestQuestionOnMessage(unittest.TestCase):
    def test_plain_message_path_stores_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"AGENTS_TRACES_DIR": str(Path(tmp) / "traces")}):
                _record(
                    "ses_q_plain",
                    "assistant",
                    "Which repo?\n1. harness\n2. traces",
                    "local",
                    "person",
                    question=QUESTION,
                )
                event = _stored_message("ses_q_plain")

        self.assertEqual(event.metadata["question"], QUESTION)

    @unittest.skipUnless("metadata_extra" in inspect.signature(record_chat_message).parameters, "agents-traces is older")
    def test_chat_message_path_stores_question_and_chat_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"AGENTS_TRACES_DIR": str(Path(tmp) / "traces")}):
                _record(
                    "ses_q_chat",
                    "assistant",
                    "Which repo?\n1. harness\n2. traces",
                    "telegram",
                    "person",
                    user_id="u_test",
                    project="harness",
                    actor={"kind": "agent", "provider": "telegram", "subject": "bot"},
                    conversation="telegram:space:channel",
                    delivery_kind="final",
                    room_mode=True,
                    question=QUESTION,
                )
                event = _stored_message("ses_q_chat")

        md = event.metadata
        self.assertEqual(md["question"], QUESTION)
        self.assertEqual(md["schema"], "agents-traces.chat/v1")
        self.assertEqual(md["actor"]["subject"], "bot")
        self.assertEqual(md["conversation"], "telegram:space:channel")
        self.assertEqual(md["delivery_kind"], "final")
        self.assertTrue(md["room_mode"])

    def test_message_without_question_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"AGENTS_TRACES_DIR": str(Path(tmp) / "traces")}):
                _record(
                    "ses_q_none",
                    "assistant",
                    "done",
                    "telegram",
                    "person",
                    actor={"kind": "agent", "provider": "telegram", "subject": "bot"},
                    conversation="telegram:space:channel",
                )
                event = _stored_message("ses_q_none")

        self.assertNotIn("question", event.metadata)
        self.assertEqual(event.metadata["schema"], "agents-traces.chat/v1")


if __name__ == "__main__":
    unittest.main()
