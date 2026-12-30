"""Home mode: the one Klanker chat owns workspace/chat/later tools."""

from __future__ import annotations

import io
import json
import os
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from runner.orchestrator import (
    HOME_PROMPT_NOTE,
    filter_orchestrator_modules,
    mode,
    orchestrator_module_allowed,
    prompt_note,
    refusal_text,
    external_note,
)

HOME_TOOLS = {
    "workspace.list",
    "workspace.create",
    "chat.start",
    "team.start",
    "chat.continue",
    "later.add",
    "later.remove",
}

_ROWS = [
    {"name": "mcp.terminal"},
    {"name": "mcp.memory.search"},
    {"name": "specialist.list"},
    {"name": "specialist.delegate"},
    {"name": "job.status"},
    {"name": "job.dispatch"},
    {"name": "mission.list"},
    {"name": "mission.create"},
    {"name": "persona.list"},
    {"name": "persona.inbox"},
    {"name": "persona.send"},
    {"name": "persona.ask"},
    {"name": "persona.handoff"},
    {"name": "mcp.delegate"},
] + [{"name": name} for name in sorted(HOME_TOOLS)]


def _env(mode_value: str) -> dict[str, str]:
    return {
        "AGENTS_ORCHESTRATOR_MODE": mode_value,
        "AGENTS_APPROVAL_MODE": "off",
        "AGENTS_APPROVAL_CMD": "",
        "AGENTS_SESSION_BIND_CMD": "",
        "AGENTS_TOOLSET": "",
    }


class TestHomeMode(unittest.TestCase):
    def test_home_mode_is_a_mode(self):
        with patch.dict(os.environ, _env("home"), clear=False):
            self.assertEqual(mode(), "home")
            self.assertEqual(prompt_note(), HOME_PROMPT_NOTE)
            self.assertIn("You are Klanker", HOME_PROMPT_NOTE)
            self.assertIn("chat.start", HOME_PROMPT_NOTE)

    def test_home_lists_chat_tools_and_hides_handout_tools(self):
        with patch.dict(os.environ, _env("home"), clear=False):
            names = {row["name"] for row in filter_orchestrator_modules(_ROWS)}
        self.assertTrue(HOME_TOOLS <= names)
        self.assertIn("mcp.terminal", names)
        self.assertIn("mcp.memory.search", names)
        self.assertIn("persona.list", names)
        self.assertIn("persona.inbox", names)
        for blocked in (
            "specialist.list",
            "specialist.delegate",
            "job.status",
            "job.dispatch",
            "mission.list",
            "mission.create",
            "persona.send",
            "persona.ask",
            "persona.handoff",
            "mcp.delegate",
        ):
            self.assertNotIn(blocked, names)

    def test_home_allows_chat_tools_and_refuses_handout_tools(self):
        with patch.dict(os.environ, _env("home"), clear=False):
            for name in HOME_TOOLS:
                with self.subTest(name=name):
                    self.assertTrue(orchestrator_module_allowed(name))
            self.assertTrue(orchestrator_module_allowed("mcp.terminal"))
            for blocked in ("specialist.delegate", "job.dispatch", "mission.create", "persona.ask", "mcp.delegate"):
                with self.subTest(blocked=blocked):
                    self.assertFalse(orchestrator_module_allowed(blocked))
            text = refusal_text("specialist.delegate")
        self.assertIn("start a chat with chat.start instead", text)

    def test_home_tools_are_hidden_and_refused_in_every_other_mode(self):
        for value in ("", "lead", "worker", "1"):
            with self.subTest(mode=value or "off"):
                with patch.dict(os.environ, _env(value), clear=False):
                    names = {row["name"] for row in filter_orchestrator_modules(_ROWS)}
                    self.assertFalse(HOME_TOOLS & names)
                    for name in HOME_TOOLS:
                        self.assertFalse(orchestrator_module_allowed(name))
                        underscore = name.replace(".", "_", 1)
                        self.assertFalse(orchestrator_module_allowed(underscore))

    def test_home_external_note_names_mcp_tools_and_profile(self):
        profile = {"display": "Ada", "work": "", "timezone": "Europe/Berlin", "language": "", "tone": ""}
        with patch.dict(os.environ, _env("home"), clear=False), patch(
            "runner.user_profile.load_user_profile", return_value=profile
        ):
            note = external_note("default")
        self.assertIn("MCP server `klanker`", note)
        self.assertIn("chat_start", note)
        self.assertIn("Never use your own sub-agents or background tasks", note)
        self.assertIn(HOME_PROMPT_NOTE, note)
        self.assertIn("Name: Ada", note)

    def test_bundled_modules_include_the_home_tools(self):
        from runner.modules import list_modules

        names = {row["name"] for row in list_modules()}
        self.assertTrue(HOME_TOOLS <= names)

    def test_workspace_create_manifest_maps_its_name_parameter(self):
        from runner.helpjson import declared_argv
        from runner.modules import find_module

        mod = find_module("workspace.create")
        self.assertEqual(declared_argv(mod, {"name": "ops"}), ["create", "ops"])


class TestWorkspaceToolCli(unittest.TestCase):
    def _standin(self, root: Path) -> tuple[Path, Path]:
        capture = root / "capture.json"
        script = root / "standin.py"
        script.write_text(
            "import json, sys\n"
            "payload = {\"tool\": sys.argv[1], \"args\": json.loads(sys.argv[2])}\n"
            f"open({str(capture)!r}, 'w').write(json.dumps(payload))\n"
            "print(json.dumps({\"ok\": True, \"echo\": payload}))\n",
            encoding="utf-8",
        )
        return script, capture

    def test_cli_dispatches_tool_name_and_one_json_object(self):
        from runner import workspace_tool

        with tempfile.TemporaryDirectory() as tmp:
            script, capture = self._standin(Path(tmp))
            cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
            with patch.dict(os.environ, {"AGENTS_WORKSPACE_CMD": cmd}, clear=False):
                out = io.StringIO()
                with redirect_stdout(out):
                    rc = workspace_tool.main(["start", "ops", "do the work", "--title", "Run it"])
            self.assertEqual(rc, 0)
            sent = json.loads(capture.read_text(encoding="utf-8"))
            self.assertEqual(sent["tool"], "chat.start")
            self.assertEqual(
                sent["args"],
                {"workspace": "ops", "text": "do the work", "title": "Run it"},
            )
            printed = json.loads(out.getvalue())
            self.assertTrue(printed["ok"])

    def test_a_team_order_keeps_its_member_lines_and_what_is_left_to_do(self):
        from runner import workspace_tool
        from runner.helpjson import declared_argv
        from runner.modules import find_module

        args = {"workspace": "ops", "text": "discuss it", "members": "nora\nBen: checks", "then": "put it online"}
        with tempfile.TemporaryDirectory() as tmp:
            script, capture = self._standin(Path(tmp))
            cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
            with patch.dict(os.environ, {"AGENTS_WORKSPACE_CMD": cmd}, clear=False), redirect_stdout(io.StringIO()):
                self.assertEqual(workspace_tool.main(declared_argv(find_module("team.start"), args)), 0)
            self.assertEqual(json.loads(capture.read_text(encoding="utf-8")), {"tool": "team.start", "args": args})

    def test_cli_dispatches_empty_object_for_workspace_list(self):
        from runner import workspace_tool

        with tempfile.TemporaryDirectory() as tmp:
            script, capture = self._standin(Path(tmp))
            cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
            with patch.dict(os.environ, {"AGENTS_WORKSPACE_CMD": cmd}, clear=False):
                with redirect_stdout(io.StringIO()):
                    rc = workspace_tool.main(["list"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(capture.read_text(encoding="utf-8"))["args"], {})

    def test_cli_missing_command_variable_is_a_clear_error(self):
        from runner import workspace_tool

        err = io.StringIO()
        with patch.dict(os.environ, {"AGENTS_WORKSPACE_CMD": ""}, clear=False):
            with redirect_stderr(err):
                with self.assertRaises(SystemExit):
                    workspace_tool.main(["list"])
        self.assertIn("AGENTS_WORKSPACE_CMD", err.getvalue())

    def test_agents_search_workspaces_reaches_stdio_tool_processes(self):
        from runner.mcp_client import _stdio_child_env

        with patch.dict(os.environ, {"AGENTS_SEARCH_WORKSPACES": "ops,private"}, clear=False):
            env = _stdio_child_env({})
        self.assertEqual(env.get("AGENTS_SEARCH_WORKSPACES"), "ops,private")


if __name__ == "__main__":
    unittest.main()


class TeamNote(unittest.TestCase):
    def test_a_team_brief_reaches_foreign_agents_with_the_role(self):
        import os
        from unittest import mock

        from runner import orchestrator

        with mock.patch.dict(os.environ, {"AGENTS_TEAM_BRIEF": "Ada and Bob", "AGENTS_ORCHESTRATOR_MODE": ""}):
            self.assertIn("Ada and Bob", orchestrator.external_note("ada"))
            with mock.patch("runner.personas.load_persona", return_value={"system_append": "Checks texts"}):
                self.assertIn("Checks texts", orchestrator.external_note("ada"))
        with mock.patch.dict(os.environ, {"AGENTS_ORCHESTRATOR_MODE": ""}):
            os.environ.pop("AGENTS_TEAM_BRIEF", None)
            self.assertNotIn("Your role", orchestrator.external_note("ada"))

    def test_agents_know_with_whom_a_workspace_is_shared(self):
        from runner import orchestrator

        with patch.dict(os.environ, {"AGENTS_SHARED_WITH": "Alex", "AGENTS_ORCHESTRATOR_MODE": ""}):
            self.assertIn("shared with Alex", orchestrator.external_note("ada"))
        with patch.dict(os.environ, {"AGENTS_SHARED_WITH": ""}):
            self.assertEqual(orchestrator.shared_note(), "")
