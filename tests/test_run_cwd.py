"""A folder for a command reaches the terminal and hides nothing from the guards."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from runner.approval import _build_preview
from runner.cordis_tools import _arguments_to_argv
from runner.helpjson import split_run
from runner import modules
from runner.shell_git import refuse_terminal_git


RUN = modules.load_module(Path(modules.__file__).parent / "modules" / "mcp.terminal.run.json")


@pytest.mark.parametrize("arguments, expected", [
    ({"argv": ["python", "t.py"], "cwd": "pkg"}, ["run", "--cwd", "pkg", "--", "python", "t.py"]),
    ({"command": "python t.py", "cwd": "pkg"}, ["run", "--cwd", "pkg", "--", "python", "t.py"]),
    ({"argv": ["run", "--cwd", "pkg", "--", "python", "t.py"]}, ["run", "--cwd", "pkg", "--", "python", "t.py"]),
    ({"argv": ["python", "t.py"]}, ["run", "--", "python", "t.py"]),
])
def test_the_folder_reaches_the_command(arguments, expected):
    assert _arguments_to_argv(RUN, arguments) == expected


@pytest.mark.parametrize("words", [["--cwd", "a", "--", "git", "push"], ["--cwd=a", "--", "git", "push"],
                                   ["--cw", "a", "--pty", "--", "git", "push"], ["--cwd", "a", "git", "push"]])
def test_an_option_never_hides_the_command(words):
    assert split_run(words) == ("a", ["git", "push"])


@pytest.fixture
def repo(tmp_path):
    sub = tmp_path / "repo"
    sub.mkdir()
    for args in (["init", "-q", "-b", "main"], ["-c", "user.name=a", "-c", "user.email=a@example.com", "commit", "-q", "--allow-empty", "-m", "x"]):
        subprocess.run(["git", *args], cwd=sub, check=True)
    return sub


def test_the_git_rules_hold_in_the_folder(repo, monkeypatch):
    monkeypatch.setenv("AGENTS_WORKDIR", str(repo.parent))
    push = ["git", "push", "--force", "origin", "main"]
    plain = refuse_terminal_git([sys.executable, "-m", "agents_terminal", "run", "--", "git", "-C", "repo", *push[1:]], None)
    assert plain
    for option in (["--cwd", "repo"], ["--cwd=repo"], ["--cwd", str(repo)]):
        assert refuse_terminal_git([sys.executable, "-m", "agents_terminal", "run", *option, "--", *push], None) == plain


def test_the_question_to_the_person_names_folder_and_command(tmp_path):
    space = SimpleNamespace(workdir=str(tmp_path))
    for args in ({"argv": ["make", "all"], "cwd": "pkg"}, ["run", "--cwd", "pkg", "--", "make", "all"]):
        shown = _build_preview("mcp.terminal.run", args, workspace=space)
        assert shown["argv"] == ["make", "all"] and shown["cwd"] == str(tmp_path.resolve() / "pkg")
