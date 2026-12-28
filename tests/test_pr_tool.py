"""The pull request tool against a recorded gh."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys

import pytest

from runner import pr_tool
from runner.approval_policy import action_keys
from runner.helpjson import declared_argv
from runner.modules import find_module

PR = {
    "number": 7, "title": "T", "state": "OPEN", "url": "https://example.test/pull/7",
    "statusCheckRollup": [
        {"__typename": "CheckRun", "name": "tests", "status": "COMPLETED", "conclusion": "FAILURE", "detailsUrl": "https://example.test/actions/runs/1/job/55"},
        {"__typename": "CheckRun", "name": "web", "status": "IN_PROGRESS", "conclusion": ""},
        {"__typename": "StatusContext", "context": "lint", "state": "SUCCESS"},
    ],
}
FAKE = '''#!{python}
import json, os, sys
args = sys.argv[1:]
with open(os.environ["GH_LOG"], "a") as log:
    log.write(json.dumps([args, sys.stdin.read() if "-" in args else ""]) + "\\n")
line = " ".join(args)
if line.startswith("pr view"): print(os.environ["GH_PR"])
elif line.startswith("run view"): print("tests\\tRun\\t2026-01-01T00:00:00.0Z assert 1 == 2")
elif "/pulls/7/comments?" in line: print(json.dumps([dict(id=9, body="Why?", user=dict(login="kim"), path="a.py", line=3)]))
elif "/branches/" in line: sys.exit(0 if os.environ.get("GH_PUSHED") else 1)
elif line.startswith("api") and "?" in line: print("[]")
else: print("https://example.test/pull/7")
'''


@pytest.fixture
def repo(tmp_path, monkeypatch):
    tools = tmp_path / "bin"
    tools.mkdir()
    gh = tools / "gh"
    gh.write_text(FAKE.replace("{python}", sys.executable))
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GH_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("GH_PR", json.dumps(PR))
    monkeypatch.setattr("runner.git_tool._workspace_confine_repo", lambda path: None)
    folder = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "trunk", str(folder)], check=True)
    for args in (["config", "user.email", "t@example.com"], ["config", "user.name", "T"], ["commit", "-q", "--allow-empty", "-m", "x"], ["checkout", "-q", "-b", "feat/x"]):
        subprocess.run(["git", "-C", str(folder), *args], check=True)
    monkeypatch.setenv("AGENTS_GIT_REPO", str(folder))
    return tmp_path


def _calls(repo):
    return [json.loads(line) for line in (repo / "log").read_text().splitlines()]


pytestmark = pytest.mark.skipif(os.name == "nt", reason="the recorded gh is a script file")


def test_view_puts_what_matters_into_one_answer(repo, capsys):
    assert pr_tool.main(["view"]) == 0
    seen = json.loads(capsys.readouterr().out)
    assert seen["checks"] == {"passed": 1, "failed": 1, "running": 1}
    assert [row["name"] for row in seen["not_passed"]] == ["tests", "web"]
    assert seen["not_passed"][0]["log"] == "assert 1 == 2"
    assert seen["comments"] == [{"id": 9, "kind": "line", "by": "kim", "text": "Why?", "file": "a.py", "line": 3}]


def test_open_needs_a_pushed_branch_of_its_own(repo, monkeypatch, capsys):
    text = ["open", "--title", "T", "--body", "- one\n- `two` $HOME"]
    assert pr_tool.main(text) == 2
    assert "push feat/x first" in capsys.readouterr().err
    monkeypatch.setenv("GH_PUSHED", "1")
    assert pr_tool.main([*text, "--base", "feat/x"]) == 2
    assert pr_tool.main(text) == 0
    args, body = _calls(repo)[-1]
    assert args[:4] == ["pr", "create", "--head", "feat/x"]
    assert body == "- one\n- `two` $HOME"


def test_an_answer_goes_into_the_thread(repo):
    assert pr_tool.main(["comment", "--number", "7", "--body", "-", "--reply-to", "9"]) == 0
    args, body = _calls(repo)[-1]
    assert "repos/{owner}/{repo}/pulls/7/comments/9/replies" in args
    assert json.loads(body) == {"body": "-"}


def test_the_catalog_row_reaches_the_program_and_the_policy(repo):
    module = find_module("pull-request")
    call = {"command": "comment", "number": 7, "body": "-x", "reply_to": 9}
    assert pr_tool.main(declared_argv(module, call)) == 0
    assert json.loads(_calls(repo)[-1][1]) == {"body": "-x"}
    assert "pull_request.comment" in action_keys(module, call)
