"""Terminal calls on a Windows host, and folders outside an unlocked workspace."""

from __future__ import annotations

import sys

import pytest

from runner import executor
from runner.cordis_tools import _arguments_to_argv
from runner.shell_git import _git_calls


def _line(command: str) -> str:
    argv = _arguments_to_argv({"name": "mcp.terminal.run"}, {"command": command})
    assert argv[:5] == ["run", "--", "powershell", "-NoProfile", "-Command"]
    return argv[5]


def test_a_windows_line_keeps_its_paths_and_chains(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert _line(r"type C:\Users\me\a.txt") == r"type C:\Users\me\a.txt"
    assert _line(r'"C:\Program Files\py\python.exe" -V') == r'& "C:\Program Files\py\python.exe" -V'
    assert _line('echo "a && b" && dir') == 'echo "a && b"; if ($?) { dir; }'
    assert _line("a && b && c") == "a; if ($?) { b; if ($?) { c; }; }"


def test_the_git_rules_see_a_windows_line(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    for command in ("cd sub && git push --force origin main", r"C:\git\git.exe push --force origin main"):
        calls = list(_git_calls(["powershell", "-NoProfile", "-Command", _line(command)], tmp_path))
        assert [args for _env, args, _cwd in calls] == [["push", "--force", "origin", "main"]]


@pytest.fixture
def place(tmp_path, monkeypatch):
    root, out = tmp_path / "ws", tmp_path / "out"
    root.mkdir()
    out.mkdir()
    (out / "a.txt").write_text("hello")
    monkeypatch.setenv("AGENTS_WORKDIR", str(root))
    monkeypatch.setenv("AGENTS_WORKSPACE", "ws1")
    monkeypatch.delenv("AGENTS_WORKDIR_LOCK", raising=False)
    return root, out


def _tool(root, *argv, **env):
    base = {"AGENTS_WORKDIR": str(root), "AGENTS_WORKSPACE": "ws1", **env}
    return executor._try_inproc_terminal([sys.executable, "-m", "agents_terminal", *argv], root, base)


def test_an_unlocked_workspace_reaches_other_folders(place):
    root, out = place
    assert "hello" in _tool(root, "read", str(out / "a.txt"))[1]
    assert "a.txt" in _tool(root, "list", str(out))[1]
    assert _tool(root, "write", str(out / "b.txt"), "--content", "x")[0] == 0
    assert _tool(root, "edit", str(out / "a.txt"), "--old", "hello", "--new", "bye")[0] == 0
    assert (out / "a.txt").read_text() == "bye"


def test_a_locked_workspace_does_not(place, monkeypatch):
    root, out = place
    monkeypatch.setenv("AGENTS_WORKDIR_LOCK", "1")
    for argv in (("read", str(out / "a.txt")), ("write", str(out / "b.txt"), "--content", "x")):
        assert "escapes" in _tool(root, *argv, AGENTS_WORKDIR_LOCK="1")[2]
    assert not (out / "b.txt").exists()

