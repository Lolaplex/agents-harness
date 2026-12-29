"""Git guards for commands typed into the terminal tool.

The git tool refuses force pushes, pushes to protected branches and foreign
authors. The same command in the terminal gets the same check and message.
This reads the command, it does not run it: a script file, an alias or a
variable that builds the word ``git`` is not seen.
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .helpjson import split_run
from .git_tool import (
    GitToolError,
    current_branch,
    default_branch,
    guard_branch_delete,
    guard_commit,
    guard_push,
    load_git_policy,
    parse_identity,
    parse_push,
    _read_ident,
)

_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "cmd", "powershell", "pwsh"})
_WRAPPERS = frozenset({"env", "sudo", "command", "exec", "nohup", "time"})
_KEYWORDS = frozenset({"then", "do", "else", "elif", "if", "while", "until", "!", "{"})
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_GIT_VALUE = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--config-env"})
_DELETE = re.compile(r"^(--delete|-[a-zA-Z]*[dD][a-zA-Z]*)$")
_MAX_DEPTH = 4


def _bin(token: str) -> str:
    name = re.split(r"[\\/]", token)[-1].lower()
    return name[:-4] if name.endswith((".exe", ".cmd", ".bat")) else name


def _simple_commands(text: str) -> list[list[str]]:
    """Split a shell line at its operators. Quoted text stays one word."""
    lexer = shlex.shlex(text.replace("\\\n", " ").replace("\n", " ; "), posix=True, punctuation_chars=";|&()`")
    lexer.whitespace_split = True
    lexer.commenters = ""
    out: list[list[str]] = [[]]
    for token in lexer:
        if token and set(token) <= set(";|&()`"):
            out.append([])
        else:
            out[-1].append(token)
    return [words for words in out if words]


def _git_calls(argv: Sequence[str], cwd: Path, depth: int = 0) -> Iterator[tuple[list[str], list[str], Path]]:
    """Yield ``(assignments, git arguments, directory)`` for each git call."""
    words = [str(w) for w in argv]
    env: list[str] = []
    while words and (
        _ASSIGN.match(words[0])
        or words[0] in _KEYWORDS
        or _bin(words[0]) in _WRAPPERS
        or (env and words[0].startswith("-"))
    ):
        env.append(words.pop(0))
    if not words:
        return
    head = _bin(words[0])
    if head == "git":
        yield env, words[1:], cwd
        return
    if head not in _SHELLS or depth >= _MAX_DEPTH:
        return
    rest = words[1:]
    while rest and rest[0].startswith("/" if head == "cmd" else "-"):
        rest.pop(0)
    # sh takes one string, cmd and PowerShell join everything that follows.
    script = " ".join(rest) if head in ("cmd", "powershell", "pwsh") else "".join(rest[:1])
    if head in ("cmd", "powershell", "pwsh"):
        script = script.replace("\\", "\\\\")  # a backslash is part of a path there
    try:
        commands = _simple_commands(script)
    except ValueError:
        # The shell would not run an unbalanced line either.
        return
    for command in commands:
        if command[0] == "cd" and len(command) > 1:
            cwd = cwd / Path(command[-1]).expanduser()
            continue
        yield from _git_calls(command, cwd, depth + 1)


def _check(env: list[str], args: list[str], cwd: Path, workspace: Any) -> None:
    config: list[str] = []
    while args and args[0].startswith("-"):
        flag, _, value = args[0].partition("=")
        args = args[1:]
        if flag in _GIT_VALUE and not value and args:
            value, args = args[0], args[1:]
        if flag == "-C":
            cwd = cwd / Path(value).expanduser()
        elif flag in ("-c", "--config-env"):
            config.append(value.lower())
    if not args or args[0] not in ("push", "branch", "commit"):
        return
    command, rest = args[0], args[1:]
    policy = load_git_policy(workspace)
    if command == "push":
        if any("$" in word for word in rest):
            raise GitToolError("write the branch name out, a push cannot be checked with a variable")
        guard_push(parse_push(rest), policy, current=current_branch(cwd), default=default_branch(cwd))
    elif command == "branch":
        if any(_DELETE.match(word) for word in rest):
            for name in (word for word in rest if not word.startswith("-")):
                guard_branch_delete(name, policy, default=default_branch(cwd))
    elif policy.author_mode != "off":
        if any(c.startswith(("user.", "author.", "committer.")) for c in config) or any(
            word.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_")) for word in env
        ):
            raise GitToolError("the commit author is set by the workspace")
        requested = None
        for index, word in enumerate(rest):
            if word == "--author" or word.startswith("--author="):
                text = word.partition("=")[2] or "".join(rest[index + 1 : index + 2])
                requested = parse_identity(text)
                if requested is None:
                    raise GitToolError("author must be 'Name <email>'")
        author = _read_ident(cwd, "GIT_AUTHOR_IDENT")
        committer = _read_ident(cwd, "GIT_COMMITTER_IDENT")
        required = guard_commit(policy, author=author, committer=committer, requested_author=requested)
        if required is not None and (author != required or committer != required):
            # The git tool sets the identity itself; a typed command cannot.
            raise GitToolError(f"commit as {required.render()} with the git tool")


def refuse_terminal_git(
    cmd: Sequence[str],
    cwd: str | Path | None,
    env: Mapping[str, str] | None = None,
    workspace: Any = None,
) -> str | None:
    """The refusal for ``… agents_terminal run|bg …``, or ``None``."""
    if "agents_terminal" not in cmd:
        return None
    words = list(cmd)[list(cmd).index("agents_terminal") + 1 :]
    if not words or words[0] not in ("run", "bg"):
        return None
    folder, words = split_run(words[1:])
    base = Path(str((env or os.environ).get("AGENTS_WORKDIR") or cwd or Path.cwd())).expanduser() / folder
    try:
        for assignments, args, folder in _git_calls(words, base):
            _check(assignments, args, folder, workspace)
    except GitToolError as exc:
        return exc.message
    return None
