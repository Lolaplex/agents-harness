import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from runner.approval import _command_argv
from runner.loop import LOOP_TRAILER_MARKER, main as loop_main
from runner.providers import CompletionResult


def _env(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "AGENTS_HOST_DIR": str(root / "host"),
            "AGENTS_TRACES_DIR": str(root / "traces"),
            "AGENTS_IDENTITY_PATH": str(root / "identity.json"),
        }
    )
    env.pop("AGENTS_WORKSPACE", None)
    env.pop("AGENTS_ROOM_MODE", None)
    env.pop("AGENTS_CHAT_TARGET", None)
    env.pop("AGENTS_CONVERSATION", None)
    return env


def _trailer(out: str) -> dict:
    return json.loads(out.split(LOOP_TRAILER_MARKER, 1)[1].strip().splitlines()[-1])


def _trace_rows(root: Path) -> list[dict]:
    rows = []
    for path in (root / "traces").glob("*.jsonl"):
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return rows


class TestChatRoomLoop(unittest.TestCase):
    def test_conversation_actor_and_room_mode_are_recorded_on_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, _env(root), clear=True):
                with redirect_stdout(out), redirect_stderr(err):
                    rc = loop_main(
                        [
                            "--channel", "discord",
                            "--user", "111",
                            "--new-session",
                            "--conversation", "discord:g1:c1",
                            "--chat-target", "discord:g1:c1",
                            "--actor-json", json.dumps({"kind": "user", "provider": "discord", "subject": "111", "display_name": "Ada"}),
                            "--platform-message-id", "m1",
                            "--room-mode",
                            "--message", "hello room",
                            "--complete",
                            "--provider", "echo",
                            "--deliver", "buffered",
                        ]
                    )
            self.assertEqual(rc, 0, err.getvalue())
            meta = _trailer(out.getvalue())
            self.assertEqual(meta["conversation"], "discord:g1:c1")
            self.assertEqual(meta["chat_target"], "discord:g1:c1")
            rows = _trace_rows(root)
            messages = [r for r in rows if r.get("type") == "message"]
            self.assertGreaterEqual(len(messages), 2)
            user_row = next(r for r in messages if r.get("metadata", {}).get("role") == "user")
            self.assertEqual(user_row["metadata"]["conversation"], "discord:g1:c1")
            self.assertEqual(user_row["metadata"]["actor"]["display_name"], "Ada")
            self.assertEqual(user_row["metadata"]["platform"]["message_id"], "m1")
            self.assertTrue(user_row["metadata"]["room_mode"])
            self.assertEqual(user_row["origin_class"], "first_party")
            self.assertEqual(user_row["producer"], "runner.loop")

    def test_two_room_members_share_one_session_but_keep_distinct_users(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def run_turn(user: str, name: str, *, new_session: bool = False, conversation: str = "discord:g1:c1") -> tuple[dict, list[dict]]:
                out, err = io.StringIO(), io.StringIO()
                argv = [
                    "--channel", "discord",
                    "--user", user,
                    "--actor-json", json.dumps({"kind": "user", "provider": "discord", "subject": user, "display_name": name}),
                    "--message", f"hello from {name}",
                    "--complete",
                    "--provider", "echo",
                    "--deliver", "buffered",
                ]
                if new_session:
                    argv.append("--new-session")
                if conversation:
                    argv.extend(["--conversation", conversation, "--room-mode"])
                with patch.dict(os.environ, _env(root), clear=True):
                    with redirect_stdout(out), redirect_stderr(err):
                        rc = loop_main(argv)
                self.assertEqual(rc, 0, err.getvalue())
                return _trailer(out.getvalue()), _trace_rows(root)

            first, _ = run_turn("111", "Ada", new_session=True)
            second, rows = run_turn("222", "Bob")
            self.assertEqual(second["session"], first["session"])
            user_rows = [r for r in rows if r.get("type") == "message" and r.get("metadata", {}).get("role") == "user"]
            user_ids = {r["metadata"].get("user_id") for r in user_rows}
            self.assertEqual(len(user_ids), 2)
            actors = {r["metadata"].get("actor", {}).get("subject") for r in user_rows}
            self.assertEqual(actors, {"111", "222"})

            dm, _ = run_turn("222", "Bob", conversation="")
            self.assertNotEqual(dm["session"], first["session"])

    def test_room_assembly_suppresses_private_profile_and_labels_current_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, err = io.StringIO(), io.StringIO()
            actor = {"kind": "user", "provider": "discord", "subject": "111", "display_name": "Ada"}
            with patch.dict(os.environ, _env(root), clear=True):
                with patch(
                    "runner.user_profile.load_user_profile",
                    return_value={"display": "PRIVATE-DISPLAY", "work": "PRIVATE-WORK", "timezone": "Europe/Berlin"},
                ):
                    with redirect_stdout(out), redirect_stderr(err):
                        rc = loop_main(
                            [
                                "--channel", "discord",
                                "--user", "111",
                                "--new-session",
                                "--conversation", "discord:g1:c1",
                                "--chat-target", "discord:g1:c1",
                                "--actor-json", json.dumps(actor),
                                "--room-mode",
                                "--message", "hello room",
                                "--assemble-only",
                            ]
                        )
            self.assertEqual(rc, 0, err.getvalue())
            payload = json.loads(out.getvalue())
            system = payload["messages"][0]["content"]
            self.assertNotIn("PRIVATE-DISPLAY", system)
            self.assertNotIn("PRIVATE-WORK", system)
            self.assertNotIn("Europe/Berlin", system)
            self.assertNotIn("discord:111", system)
            self.assertIn("agents-reactions", system)
            self.assertEqual(payload["messages"][-1]["content"], "Ada: hello room")

    def test_empty_text_reaction_goes_to_trailer_without_text_bubble(self):
        class ReactProvider:
            def complete(self, req):
                return CompletionResult(text='<agents-reactions>[{"emoji":"👍"}]</agents-reactions>')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, _env(root), clear=True):
                with patch("runner.loop.get_provider", return_value=ReactProvider()):
                    with redirect_stdout(out), redirect_stderr(err):
                        rc = loop_main(
                            [
                                "--channel", "discord",
                                "--user", "111",
                                "--new-session",
                                "--conversation", "discord:g1:c1",
                                "--chat-target", "discord:g1:c1",
                                "--message", "thanks",
                                "--complete",
                                "--provider", "fake",
                                "--deliver", "buffered",
                            ]
                        )
            self.assertEqual(rc, 0, err.getvalue())
            body = out.getvalue().split(LOOP_TRAILER_MARKER, 1)[0]
            self.assertNotIn("agents-reactions", body)
            self.assertNotIn("(empty)", body)
            meta = _trailer(out.getvalue())
            self.assertEqual(meta["reactions"], [{"emoji": "👍", "target": "trigger"}])
            assistant_rows = [
                r for r in _trace_rows(root)
                if r.get("type") == "message" and r.get("metadata", {}).get("role") == "assistant"
            ]
            self.assertEqual(assistant_rows, [])

    def test_steering_file_reaches_next_tool_round_and_trace(self):
        requests = []

        class ToolThenDone:
            def complete(self, req):
                requests.append(req)
                if len(requests) == 1:
                    steer.write_text(
                        json.dumps({"kind": "steering", "text": "use the narrow fix", "actor": {"display_name": "Bob", "provider": "discord", "subject": "222"}}) + "\n",
                        encoding="utf-8",
                    )
                    return CompletionResult(
                        text="",
                        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "list_catalog", "arguments": "{}"}}],
                    )
                return CompletionResult(text="done")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            steer = root / "job.steer.jsonl"
            env = _env(root)
            env["AGENTS_STEER_FILE"] = str(steer)
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch("runner.loop.get_provider", return_value=ToolThenDone()):
                    with redirect_stdout(out), redirect_stderr(err):
                        rc = loop_main(
                            [
                                "--channel", "discord",
                                "--user", "111",
                                "--new-session",
                                "--conversation", "discord:g1:c1",
                                "--room-mode",
                                "--message", "fix it",
                                "--complete",
                                "--provider", "fake",
                                "--deliver", "buffered",
                            ]
                        )
            self.assertEqual(rc, 0, err.getvalue())
            self.assertGreaterEqual(len(requests), 2)
            second = requests[1].messages
            self.assertTrue(any("[Steering from Bob] use the narrow fix" in str(m.get("content") or "") for m in second))
            rows = _trace_rows(root)
            steering = [r for r in rows if r.get("metadata", {}).get("delivery_kind") == "steering"]
            self.assertEqual(len(steering), 1)
            self.assertEqual(steering[0]["metadata"]["actor"]["display_name"], "Bob")
            self.assertNotIn("user_id", steering[0]["metadata"]["actor"])

    def test_approval_command_substitutes_host_chat_target(self):
        with patch.dict(
            os.environ,
            {
                "AGENTS_APPROVAL_CMD": "agents-relay approve --user {user} --chat-target {chat_target}",
                "AGENTS_CHAT_TARGET": "discord:g1:c1",
            },
        ):
            argv = _command_argv("111")
        self.assertIn("111", argv)
        self.assertIn("discord:g1:c1", argv)
        self.assertNotIn("{chat_target}", argv)


if __name__ == "__main__":
    unittest.main()
