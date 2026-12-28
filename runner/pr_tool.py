"""Pull requests as a tool: open one, read its state, answer in it.

A thin layer over the ``gh`` program, which holds the sign-in. It exists for
what plain ``gh`` in a terminal does badly in a chat: one call gives checks,
the end of a failed log and open review comments in a short form, and each
write has a name the approval policy knows. Merging is left to the person.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .git_tool import GitToolError, _git_env, _print_proc, _resolve_repo, current_branch, default_branch

_FIELDS = "number,title,state,isDraft,url,headRefName,baseRefName,mergeable,reviewDecision,statusCheckRollup"
_GOOD = {"SUCCESS", "NEUTRAL", "SKIPPED"}
_LOG_LINES = 40
_TEXT = 1500


def _gh(args: list[str], repo: Path, *, stdin: str | None = None, timeout: float = 45) -> subprocess.CompletedProcess[str]:
    env = {**_git_env(), "GH_PROMPT_DISABLED": "1", "NO_COLOR": "1", "GH_NO_UPDATE_NOTIFIER": "1"}
    try:
        return subprocess.run(["gh", *args], cwd=repo, env=env, input=stdin, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise GitToolError("pull requests need the GitHub program gh, installed and signed in on this computer") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitToolError(f"gh timed out: {' '.join(args[:2])}") from exc


def _json(args: list[str], repo: Path) -> Any:
    done = _gh(args, repo)
    if done.returncode != 0:
        raise GitToolError((done.stderr or done.stdout).strip()[:500] or "gh failed")
    return json.loads(done.stdout or "null")


def _short(text: Any) -> str:
    text = str(text or "").strip()
    return text if len(text) <= _TEXT else text[:_TEXT] + " …"


def _check(row: dict[str, Any]) -> dict[str, str]:
    """One check. GitHub mixes two forms: runs of actions, and plain statuses."""
    done = row.get("status", "COMPLETED") == "COMPLETED"
    result = str(row.get("conclusion") or row.get("state") or "").upper()
    state = "running" if not done or result in ("", "PENDING", "EXPECTED") else "passed" if result in _GOOD else "failed"
    return {"name": str(row.get("name") or row.get("context") or ""), "state": state,
            "url": str(row.get("detailsUrl") or row.get("targetUrl") or "")}


def _failed_log(url: str, repo: Path) -> str:
    job = re.search(r"/job/(\d+)", url)
    if not job:
        return ""
    lines = _gh(["run", "view", "--job", job[1], "--log-failed"], repo).stdout.splitlines()
    # "<job>\t<step>\t<time> <text>": only the text says something.
    texts = [re.sub(r"^\S+Z ", "", line.split("\t", 2)[-1]) for line in lines]
    return "\n".join(text[:300] for text in texts[-_LOG_LINES:])


def _comments(number: int, repo: Path) -> list[dict[str, Any]]:
    out = []
    base = "repos/{owner}/{repo}"
    for kind, path in (("line", f"{base}/pulls/{number}/comments"), ("review", f"{base}/pulls/{number}/reviews"),
                       ("general", f"{base}/issues/{number}/comments")):
        for row in _json(["api", f"{path}?per_page=100"], repo) or []:
            if not str(row.get("body") or "").strip():
                continue
            item = {"id": row["id"], "kind": kind, "by": (row.get("user") or {}).get("login", ""), "text": _short(row["body"])}
            if kind == "line":
                item |= {"file": row.get("path"), "line": row.get("line") or row.get("original_line")}
                if row.get("in_reply_to_id"):
                    item["reply_to"] = row["in_reply_to_id"]
            out.append(item)
    return out


def view(repo: Path, number: int = 0) -> dict[str, Any]:
    """State, checks and comments of a pull request, by default the one of
    the current branch."""
    row = _json(["pr", "view", *([str(number)] if number else []), "--json", _FIELDS], repo)
    checks = [_check(check) for check in row.pop("statusCheckRollup", None) or []]
    for check in [c for c in checks if c["state"] == "failed"][:3]:
        check["log"] = _failed_log(check["url"], repo)
    row["checks"] = {state: sum(c["state"] == state for c in checks) for state in ("passed", "failed", "running")}
    row["not_passed"] = [c for c in checks if c["state"] != "passed"]
    row["comments"] = _comments(int(row["number"]), repo)
    return row


def _view(args: argparse.Namespace, repo: Path) -> int:
    print(json.dumps(view(repo, args.number), ensure_ascii=False, indent=1))
    return 0


def _open(args: argparse.Namespace, repo: Path) -> int:
    head = current_branch(repo)
    if not head or head == (args.base or default_branch(repo)):
        raise GitToolError("a pull request needs a branch of its own")
    if not _gh(["api", f"repos/{{owner}}/{{repo}}/branches/{head}", "--silent"], repo).returncode == 0:
        raise GitToolError(f"push {head} first, with the git tool")
    command = ["pr", "create", "--head", head, "--title", args.title, "--body-file", "-"]
    if args.base:
        command += ["--base", args.base]
    if args.draft:
        command.append("--draft")
    return _print_proc(_gh(command, repo, stdin=args.body))


def _comment(args: argparse.Namespace, repo: Path) -> int:
    if not args.reply_to:
        return _print_proc(_gh(["pr", "comment", str(args.number), "--body-file", "-"], repo, stdin=args.body))
    path = f"repos/{{owner}}/{{repo}}/pulls/{args.number}/comments/{args.reply_to}/replies"
    return _print_proc(_gh(["api", path, "--method", "POST", "--input", "-", "--jq", ".html_url"], repo, stdin=json.dumps({"body": args.body})))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m runner.pr_tool")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("view")
    show.add_argument("--number", type=int, default=0)
    create = commands.add_parser("open")
    create.add_argument("--title", required=True)
    create.add_argument("--body", required=True)
    create.add_argument("--base", default="")
    create.add_argument("--draft", action="store_true")
    comment = commands.add_parser("comment")
    comment.add_argument("--number", type=int, required=True)
    comment.add_argument("--body", required=True)
    comment.add_argument("--reply-to", type=int, default=0)
    for command in (show, create, comment):
        command.add_argument("--repo", default="")
    words = list(sys.argv[1:] if argv is None else argv)
    for flag in ("--title", "--body"):
        # A text may start with a dash.
        if flag in words[:-1]:
            at = words.index(flag)
            words[at:at + 2] = [f"{flag}={words[at + 1]}"]
    args = parser.parse_args(words)
    try:
        return {"view": _view, "open": _open, "comment": _comment}[args.command](args, _resolve_repo(args.repo))
    except GitToolError as exc:
        print(exc.message, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
