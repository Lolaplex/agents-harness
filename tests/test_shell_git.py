"""The terminal tool refuses what the git tool refuses."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from runner.executor import execute_job
from runner.shell_git import refuse_terminal_git

FORCE = "refused: force-push is blocked (topic)"
MAIN = "refused: push to protected branch trunk"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in [k for k in os.environ if k.startswith(("AGENTS_", "GIT_"))]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("AGENTS_HOST_DIR", str(tmp_path / "host"))
    path = tmp_path / "repo"
    path.mkdir()
    monkeypatch.setenv("AGENTS_WORKDIR", str(path))
    for args in (
        ["init", "-q", "-b", "trunk"],
        ["config", "user.name", "Test User"],
        ["config", "user.email", "test@example.com"],
        ["commit", "-q", "--allow-empty", "-m", "init"],
        ["symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/trunk"],
        ["checkout", "-q", "-b", "topic"],
    ):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    return path


def refusal(*argv: str) -> str | None:
    return refuse_terminal_git([sys.executable, "-m", "agents_terminal", "run", "--", *argv], None)


@pytest.mark.parametrize("line, message", [
    ("git push --force", FORCE),
    ("git push origin +topic", FORCE),
    ("git fetch && git push -f origin topic", FORCE),
    ("(X=1 git push --force-with-lease)", FORCE),
    ("env X=1 /usr/bin/git push --force", FORCE),
    ("bash -lc 'git push --force'", FORCE),
    ("if true; then git push --force; fi", FORCE),
    ("git push origin HEAD:trunk", MAIN),
    ('cd /elsewhere; git -C "{repo}" push origin trunk', MAIN),
    ("git branch -D trunk", "refused: delete of protected branch trunk"),
    ("git push origin $BRANCH", "refused: write the branch name out, a push cannot be checked with a variable"),
])
def test_refused_inside_a_shell(repo: Path, line: str, message: str) -> None:
    assert refusal("sh", "-c", line.replace("{repo}", repo.as_posix())) == message


@pytest.mark.parametrize("line", [
    "git push -u origin topic",
    "git status; git log --oneline -5",
    "git branch -D old-topic",
    "echo 'git push --force'",
    "grep -rn 'git push --force' docs",
    "git commit -m 'never git push --force'",
])
def test_ordinary_commands_pass(repo: Path, line: str) -> None:
    assert refusal("sh", "-c", line) is None


def test_direct_command_and_windows_shells(repo: Path) -> None:
    assert refusal("git", "push", "--force") == FORCE
    assert refusal("cmd", "/c", "git", "push", "--force") == FORCE
    assert refusal("powershell", "-NoProfile", "-Command", "git push --force") == FORCE


def test_foreign_author_is_refused(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTS_GIT_AUTHORS", "Test User <test@example.com>")
    assert refusal("git", "commit", "-m", "x") is None
    assert "not in the allowed list" in str(refusal("git", "commit", "--author", "Bot <b@example.com>", "-m", "x"))
    assert "set by the workspace" in str(refusal("git", "-c", "user.name=Bot", "commit", "-m", "x"))
    monkeypatch.setenv("AGENTS_GIT_AUTHOR_MODE", "require")
    monkeypatch.setenv("AGENTS_GIT_AUTHORS", "Else <else@example.com>")
    assert "with the git tool" in str(refusal("git", "commit", "-m", "x"))


def test_the_refused_command_never_runs(repo: Path, tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    result = execute_job(
        {"name": "mcp.terminal", "verb": "python -m agents_terminal", "rests_on": "t", "cadence": "on_request"},
        log_path=None,
        extra_argv=["run", "--", "sh", "-c", f"touch {marker}; git push --force"],
    )
    assert result["status"] == "ERROR"
    assert result["stderr"] == FORCE
    assert not marker.exists()
