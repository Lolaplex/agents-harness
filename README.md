<h1 align="center">agents-harness</h1>

<p align="center">
  <a href="https://github.com/Lolaplex/agents-harness/releases"><img src="https://img.shields.io/badge/version-0.2.0-blue.svg?style=flat-square" alt="Version 0.2.0"></a>
  <a href="https://modelcontextprotocol.io"><img src="https://img.shields.io/badge/MCP-Standard-orange.svg?style=flat-square" alt="MCP"></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pypi.org/project/agents-harness/"><img src="https://img.shields.io/pypi/v/agents-harness.svg?style=flat-square" alt="PyPI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <strong>Declarative scheduled flow runner, per-request agent loop, and job kernel for local agent services.</strong><br>
  Python standard library + `agents-workspace` only. No Celery, no Redis, no cron daemons.
</p>

---

## Quickstart

```bash
pip install agents-harness
```

Optional FastMCP server support:

```bash
pip install "agents-harness[mcp]"
```

Optional trace sealing and audit (`--seal`, `mcp.traces.seal`, `mcp.traces.audit`) need agents-traces 0.1.0 or newer:

```bash
pip install "agents-harness[traces]"
```

Calendar tools (`mcp.calendar.add`, `mcp.calendar.update`, `mcp.calendar.list`) forward to the agents-calendar CLI. `--calendar` needs agents-calendar 0.1.0 or newer. Prefer local wall time (`2026-11-29T16:00:00`) plus an optional IANA `timezone`. When `timezone` is omitted the zone is `CALDAV_TIMEZONE` or `timezone` in the credentials file, then the calendar's CalDAV calendar-timezone, then the host zone, then UTC. `Z` and numeric offsets stay absolute instants. Do not convert a wall time to UTC first. All-day events are `YYYY-MM-DD` or `all_day=true` on add (`dtend` is exclusive). Returned all-day fields are dates. Timed `dtstart` stays the UTC instant; show `dtstart_local`, `timezone`, and `all_day`. A daylight-saving gap or ambiguous naive time is an error; retry that instant with an explicit offset. `mcp.calendar.list` returns a JSON array sorted by start time; keep the range narrow.

> [!TIP]
> **🤖 Agent-Driven Setup:**
> Give your coding agent **this repo** (clone or URL), then tell it to **"install agents-harness and register the mcp runner in your host configuration."**

---

## Architecture

| Layer | Responsibility | Components |
| :--- | :--- | :--- |
| **Agent Loop** | Per-request reconstructed trace & tool turns | `runner.loop` |
| **Job Kernel** | Declarative Cordis catalog & deterministic execution | `runner.kernel`, `runner.cordis_tools` |
| **Schedules** | Manifest-defined care flows & dynamic reminders | `runner.executor`, `runner.schedule` |
| **Providers** | Streaming completions & OpenAI-compatible tools | `runner.providers` |
| **Identity** | Decoupled alias, user, and session directory | `<host>/users.json` |

- **Per-request loop (`runner.loop`)**: Reconstructs conversation traces on demand. Cordis modules (`runner/modules/*.json`) map as tools into OpenAI-compatible tool calling rounds.
- **Strict Layering (Cordis Principle)**: The executor owns no domain state or complex semantics. It strictly executes declared CLI verbs and inspects exit codes (`0 = healthy`).
- **Durable Manifests (Koru Principle)**: Scheduled tasks are declared in `runner/schedules/*.json`. Dynamic reminders are managed via `runner.schedule`.
- **Zero Bloat**: Python standard library (`subprocess`, `json`, `pathlib`, `urllib`) plus `agents-workspace` for the Host/Workspace path contract.

---

## Capabilities & Roadmap

### Core Capabilities (Implemented)

- [x] **Per-turn Execution Loop (`runner.loop`)**: Stateless reconstructed conversation trace per turn.
- [x] **Cordis CLI Tool Round**: Declared CLI verbs (`runner/modules/*.json`) mapped as OpenAI-compatible function tools.
- [x] **Job Kernel (`runner.kernel`)**: Declarative AST checking, mixing, and deterministic term reduction (`norm`, `konst`, `comp`, `app`).
- [x] **Koru Schedules (`runner.executor`)**: Declarative scheduled flow manifests (`runner/schedules/*.json`) with exit code health semantics (`exit 0 = healthy`).
- [x] **Dynamic Reminders (`runner.schedule`)**: Dynamic one-shot, cron, and routine jobs. `tick()` is in-process safe (file lock, timezone, grace window) and still callable from host cron.
- [x] **Approval gate**: `AGENTS_APPROVAL_CMD` / `AGENTS_APPROVAL_MODE` before mutating `call_job` tools.
- [x] **Untrusted tool fence**: tool results are wrapped for the model; redaction stays.
- [x] **External MCP client**: `<host>/mcp.json` tools show up as `mcp.<server>.<tool>`.
- [x] **Skills**: `skill.list` / `skill.load` read `<ws>/skills/*/SKILL.md`.
- [x] **Attachments**: `--attach` sends images as vision parts when vision is enabled.
- [x] **Provider Streaming**: Streaming completions with prefill (`first_byte_sec`) and stall (`idle_sec`) hang detection.
- [x] **Decoupled Identity**: Decoupled alias (`telegram:123`), user (`u_...`), and session (`ses_...`) directory.
- [x] **FastMCP Interface (`runner.mcp_server`)**: Exposes `list_catalog`, `load_schema`, and `call_job` for MCP hosts.
- [x] **Zero Bloat Runtime**: Python standard library + `agents-workspace` only (no Celery, no Redis, no cron daemons).

### Planned (Roadmap)

- [ ] **Formal Kernel Verification**: Lean 4 formalization export of Cordis job combinators.
- [ ] **Decentralized Identity (DID)**: Native Ed25519 `did:key` resolution and proof exchange.
- [ ] **Multi-Agent Orchestration**: A2A peer execution mesh with cryptographically signed task mailboxes.
- [ ] **Adaptive Cadence**: Self-tuning care flow intervals based on host execution history.

---

## CLI & Modules

| Command / Entrypoint | Description |
| :--- | :--- |
| `agents-harness` (`runner.executor`) | Run and validate scheduled flows (`--all`, `--run <name>`, `--validate`) |
| `agents-harness-loop` (`runner.loop`) | Per-request agent loop (`--complete`, `--assemble-only`, `--call <verb>`) |
| `agents-harness-kernel` (`runner.kernel`) | Inspect and reduce declarative Cordis job terms (`--alphabet`, `--check`, `--reduce`) |
| `agents-harness-mcp` (`runner.mcp_server`) | FastMCP server exposing `list_catalog`, `load_schema`, and `call_job` |
| `python -m runner.schedule` | Dynamic schedule runner (`add`, `list`, `remove`, `tick`) |

### Example Commands

```bash
# Validate all scheduled manifests
python -m runner.executor --validate

# Run all scheduled tasks once
python -m runner.executor --all

# List discovered Cordis modules and tool bindings
python -m runner.loop --list-modules
python -m runner.loop --list-tools
python -m runner.loop --list-providers

# Assemble a turn (context + prompt) without calling provider
python -m runner.loop --user 123 --message "hello" --assemble-only

# Complete request with a provider
python -m runner.loop --user probe --message "status report" --complete --provider openai.default

# Tick dynamic due reminders (also safe to call in-process from klanker serve)
python -m runner.schedule tick

# Assemble a turn with an image (vision parts when AGENTS_VISION=1)
python -m runner.loop --user 123 --message "what is this?" --attach ./shot.png --assemble-only
```

---

## Approval, skills, schedules, attachments

Mutating `call_job` tools ask first when `AGENTS_APPROVAL_CMD` is set. `{user}` in that command becomes the turn's channel user. `AGENTS_APPROVAL_MODE=ask` gates mutators (the default once a command is set). Creating or listing a schedule does not ask in `ask` mode; removing one does. `strict` gates every tool that is not read-only, including schedule create. `off`, or no command, keeps the old behavior. Exit 0 approves, 1 denies, 2 is timeout/unavailable (denied). A denial tells the model not to retry.

Per-action rules sit on that tier. They do not replace it. A rule is `{"action": "git.push:*", "decision": "ask"}` (also `deny` or `allow`). Put the list in host `agents.json` or workspace `config.json` under `approval.rules`, in the file `AGENTS_APPROVAL_POLICY`, or in `AGENTS_APPROVAL_RULES`. Matching rules accumulate. The strictest match wins, so `allow` does not cancel a prompt `ask` or `strict` already requires, and it does not cancel a `deny`. `deny` blocks even when the mode is `off` and no command is set. `ask` prompts only when a command is set, including for a read-only call the tier would skip. With no rules the gate is unchanged.

Action keys are `tool:<module>`, `cmd:<command>` when a declared command matches, the command spec's `action` string, and keys the git tool adds (`git.push`, `git.push:<branch>`, `git.force_push:<branch>`). A manifest declares a stable id without the harness guessing from the command name:

```json
"delete": {"side_effects": "mutating", "action": "fs.delete"}
```

`register_action_classifier(fn)` appends keys for a host. It cannot remove keys.

The `git` module (`python -m runner.git_tool`) is the guarded git surface: `status`, `diff`, `log`, `show`, `rev-parse`, `add`, `commit`, `push`, `checkout` / `switch`, `branch`, and `policy`. The default branch is protected when git records it (`origin/HEAD`, or the only local branch). A branch name is never assumed. Push and delete of a protected branch are refused. Force-push (`--force`, `--force-with-lease`, `--force-if-includes`, a `+` refspec, `--mirror`) is refused. `AGENTS_GIT_FORCE_PUSH=allow` permits force-push to a branch that is not protected. `AGENTS_GIT_PROTECTED` replaces the protected list (`$default` is the detected branch, `none` protects nothing). Commit author and committer are not checked unless `authors` is set. `author_mode=allow` refuses a commit whose author or committer is outside that list. `author_mode=require` needs exactly one identity and sets both for that commit only. It does not write git config. The same fields live under config key `git`. A push is blocked when `$default` is configured and the default branch cannot be detected. These guards apply to the `git` tool. A shell started through another module is not intercepted.

The `pull-request` module (`python -m runner.pr_tool`) covers GitHub pull requests: `view` (checks, the end of failed logs, comments), `open` and `comment`, also as a reply in a review thread. It needs the signed-in `gh` program. It does not merge.

Recall before a turn is off. `AGENTS_RECALL=1`, or `"recall": {"enabled": true}` in workspace config, adds one instruction line. Hits are a separate fenced message, capped by `AGENTS_RECALL_MAX_CHARS` (default 4000) and `AGENTS_RECALL_MAX_HITS` (default 5). Sources (`AGENTS_RECALL_SOURCES`, default `registered,command,repo`) are in-process providers (`register_recall_provider`), `AGENTS_RECALL_CMD` (JSON on stdin, JSON hits or plain text on stdout), and a bounded text scan of `AGENTS_RECALL_ROOT` or the workspace workdir. No memory package is imported. `AGENTS_RECALL=0` turns it off even when config enables it. `python -m runner.recall_eval` scores replies for cases whose fact is already known: using it or searching passes; asking for it does not. Leave recall off until those cases pass for the transcripts you care about.

Side effects on a help-json command, or on any manifest that carries the same fields, use `side_effects` (`read-only` or `mutating`), then `mutates`, then `annotations.readOnlyHint`. The command name is not a signal, and neither is the text of the arguments. A command or a module with none of those fields is mutating. `AGENTS_APPROVAL_MODE` still defaults to `off` when no approval command is set, so those tools run without a prompt until someone opts into `ask` or `strict`. In `ask` and `strict`, a module that used to look read-only only because its name ended in `search` or `list` is now asked, unless the manifest sets one of those fields. Bundled manifests set `mutates`. Creating or listing a schedule still does not ask in `ask` mode. `commands_from: "help-json"` runs that module's verb with `--help-json` and caches it. `mcp.terminal` sets this. A declared command is passed through and gated from its own metadata. Other terminal argv still goes to `run --` and stays mutating when help-json is missing.

`mcp.terminal` sets `"pin": true`. The system prompt then lists its hot commands with a ready `call_job` example, so a model does not need `load_schema` for every file operation. The block is capped at 2500 characters and clipped with `[pinned block clipped]`. `AGENTS_PINNED_VERBS=0` disables it. `call_job` does not pass stdin, so the `edit` example uses `--old/--new` and `write` uses `--content`.

Every tool result the model sees is wrapped in `<untrusted_data source="...">...</untrusted_data>` after redaction. Only messages the harness builds itself (approval denials, loop notices) stay outside that fence; tool text that merely starts with `Denied:` is still fenced.

Tool stdout and stderr shown to the model use `AGENTS_TOOL_OUTPUT_MAX` characters (default 32768) for the first page. Shorter output is unchanged. Longer output keeps that prefix. One `<page offset="..." next_offset="..." total="..." truncated="1" digest="..." sha256="..."/>` line is then appended, so the shown string can be longer than the cap by that single line. The same shape applies to schedule tick results and to `call_job` on the harness MCP server. Trace records (`logs/runner.jsonl` and `<ws>/traces/runner.jsonl`) still store only a 1000-character tail. The full strings are on the in-process `execute_job` result (`stdout`, `stderr`).

`call_job` name `read_content` continues that page. Pass `next` true, or `offset` set to `next_offset`. `digest` is optional for the latest page in this process; pass it for an older `<page>` or `<ref digest="..."/>`. `limit` defaults to `AGENTS_PAGE_CHARS` (32768). A negative limit reads through the end. The result is `text`, `digest` (SHA-256 of the full body), `total_chars`, `truncated`, and `next_offset` when more remains. The same names in `<ws>/config.json` or `<host>/agents.json` apply when the env var is unset (`tool_output_max`, `page_chars`). Register a backend in-process or point `AGENTS_CONTENT_READ_CMD` at a program that reads a JSON object on stdin and writes one on stdout:

```python
from runner import register_content_backend, register_final_check

def read_content(session_id, digest, offset=0, limit=32768):
    # Return text, digest (full sha256), total_chars, truncated.
    # Traces `read_content` matches this when called with those keywords.
    ...

register_content_backend(read_content)

def check(text, receipts):
    # Return a string to flag the draft, or None to accept it.
    # receipts are agents_harness.tool_receipt.v1 objects for this turn.
    return None

register_final_check(check)
```

No backend and no stored body: the tool says the content is unavailable and the model is told not to invent it. The harness does not import agents-traces or agents-memory to do this. Bytes the harness clipped are stored under `AGENTS_CONTENT_DIR` (default `<ws>/content`) and are readable without a host backend.

Recent tool context includes up to `AGENTS_HISTORY_TOOL_EVENTS` calls (default 12). Each preview is at most `AGENTS_HISTORY_TOOL_PREVIEW` characters (default 4096) plus a page tag when the body is longer.

grep, glob, and search results get a harness line after the untrusted fence: `<search files_searched="..." truncated="0|1" matches="..."/>`. The tool's own count wins, including a `truncated` line on stderr. When a finished search omits the count, the harness counts files in the workdir up to `AGENTS_SEARCH_MAX_FILES` (default 50000), skipping VCS, dependency, and cache directories. `AGENTS_SEARCH_CENSUS=0` skips that walk. Do not treat a search as complete when `files_searched` is `unknown` or `truncated` is 1.

When the workdir is a git repo, or has `AGENTS.md`, that file is added to the system prompt. `README` fills in when `AGENTS.md` is missing, and a short summary when both exist. `AGENTS_PROJECT_CONTEXT=0` turns this off. `AGENTS_PROJECT_CONTEXT_MAX` (default 24000) bounds the text.

`call_job` name `repo.pre_pr` lists test and build commands discovered from `package.json` scripts, `pyproject.toml`, `Makefile` targets, and fenced commands in `AGENTS.md`. `run` true executes that argv and nothing else. Several projects require `path`. `AGENTS_PRE_PR_TIMEOUT` (default 300 seconds) bounds each command.

A successful mutating call appends `agents_harness.tool_receipt.v1` (`tool`, `args_digest`, `success`, and the tool's own receipt object when the output contains JSON with a `schema`). For a CLI job, success is a zero exit code. `FAILED`, `TIMEOUT`, `ERROR`, and a non-zero `exit_code` are not success, even when stdout contains a receipt object or the text `error:`. The harness does not decide success by scanning tool output. Text the harness itself writes as a failure (`Denied:`, `error: timeout`, `error: non-zero exit`, `refused:`) is also not a receipt. The system prompt says to claim a side effect only when such a receipt exists. `register_final_check` may flag a draft; the loop asks for one revision and puts any remaining findings in the buffered trailer as `response_flags`. Nothing in the harness treats the word "saved" as special.

Skills live in `<ws>/skills/<name>/SKILL.md` (`AGENTS_SKILLS_DIR`, plus `AGENTS_SKILLS_EXTRA`). The system prompt lists name and description. `skill.load` returns the file. `skill.catalog` is a compatibility alias of `skill.list`.

Cron uses the job's `timezone` (else `AGENTS_TIMEZONE`, `TZ`, or `timezone` in `<ws>/config.json`). The last fired minute is stored next to the manifests so a double tick does not double-fire, and a miss inside `grace_min` (default 5) still runs once. LLM reminders and routines default to `timeout_sec` 300. `tick()` holds its file lock only while claiming or finalizing, then runs jobs outside the lock. `tick(wait=False)` returns after the claim; `python -m runner.schedule tick` waits. A failed or timed-out one-shot is removed and not retried. The failure is logged, and `last_result` stays in `tick-state.json`. Routine jobs (`--prompt`) are not executed here: register `runner.schedule.register_routine_handler`. With no handler, a routine that has a verb runs that verb; a routine with only a prompt is skipped and its slot or one-shot file is left in place. `mcp.schedule.add` copies the turn's `channel` and `user` onto the job when the call omits them.

`python -m runner.loop --detached-session --session ses_…` runs that turn in `ses_…` and restores the previous active session afterward. A session id that starts with `routine:` is detached the same way without the flag. A host cron or a platform scheduler can call `python -m runner.schedule tick` when it runs as the same user as the service. That process does not inherit environment set only on the long-running service (for example `AGENTS_APPROVAL_CMD`).

| Variable | Default | Effect |
| --- | --- | --- |
| `AGENTS_TOOL_OUTPUT_MAX` | 32768 | Max characters of the first tool page shown to the model or a schedule caller. One trailing `<page>` line is extra and can make the shown string longer than this cap |
| `AGENTS_PAGE_CHARS` | 32768 | `read_content` page size when `limit` is omitted. Workspace key `page_chars` |
| `AGENTS_CONTENT_DIR` | `<ws>/content` | Where paged tool bodies are stored for `read_content` |
| `AGENTS_CONTENT_READ_CMD` | unset | Optional host program for digests this process did not store. JSON on stdin, JSON page on stdout |
| `AGENTS_HISTORY_TOOL_EVENTS` | 12 | How many recent tool results are copied into the next turn |
| `AGENTS_HISTORY_TOOL_PREVIEW` | 4096 | Preview length for each of those results before a page tag |
| `AGENTS_PROJECT_CONTEXT` | on | `0`/`false`/`no`/`off` skips loading `AGENTS.md` / `README` from the workdir repo |
| `AGENTS_PROJECT_CONTEXT_MAX` | 24000 | Character budget for that repository context |
| `AGENTS_SEARCH_CENSUS` | on | `0`/`false`/`no`/`off` does not count files when a search omits `files_searched` |
| `AGENTS_SEARCH_MAX_FILES` | 50000 | Cap for that count. Hitting it leaves `files_searched` unknown |
| `AGENTS_SEARCH_SKIP_DIRS` | VCS, dependency, and cache names | `os.pathsep` list that replaces the default skip list. Empty means skip nothing |
| `AGENTS_PRE_PR_TIMEOUT` | 300 | Seconds for each command `repo.pre_pr` runs |
| `AGENTS_PINNED_VERBS` | 1 | `0`/`false`/`no`/`off` hides the pinned-verb block from the system prompt |
| `AGENTS_APPROVAL_TIMEOUT` | `--timeout` in the command + 15 s, else 330 s | Seconds to wait for the approval command before denying |
| `AGENTS_APPROVAL_RULES` | unset | JSON list of `{action, decision}` rules. Merged with file rules; the strictest match wins |
| `AGENTS_APPROVAL_POLICY` | unset | Path of a JSON policy file (`{"rules": [...]}` or `{"approval": {"rules": [...]}}`) |
| `AGENTS_GIT_PROTECTED` | `$default` | Comma-separated protected branches. `$default` is the detected default branch. `none` protects nothing |
| `AGENTS_GIT_FORCE_PUSH` | `deny` | `deny` blocks force-push. `allow` permits it except onto a protected branch |
| `AGENTS_GIT_AUTHORS` | unset | Allowed commit identities, `Name <email>` separated by `;`, or a JSON list. Unset means no author check |
| `AGENTS_GIT_AUTHOR_MODE` | `off` | `off` does not check. `allow` requires author and committer to be in the list. `require` sets the single configured identity for that commit |
| `AGENTS_GIT_REPO` | unset | Repository for the git tool when `--repo` is omitted |
| `AGENTS_RECALL` | off | `1` enables pre-turn recall. `0` disables it. Unset reads `recall.enabled` (default off) |
| `AGENTS_RECALL_SOURCES` | `registered,command,repo` | Which recall sources run when recall is on |
| `AGENTS_RECALL_CMD` | unset | Program that reads a JSON query on stdin and writes hits on stdout |
| `AGENTS_RECALL_MAX_CHARS` | 4000 | Character budget for retrieved notes |
| `AGENTS_RECALL_MAX_HITS` | 5 | Maximum number of retrieved notes |
| `AGENTS_SCHEDULE_GRACE_MIN` | 5 | Minutes a missed cron slot still runs once (a job's `grace_min` wins) |
| `AGENTS_SCHEDULES_DIR` | `<ws>/schedules` | Dynamic reminder manifests; also an overlay for `runner.executor` schedules |
| `AGENTS_BUNDLED_SCHEDULES` | `1` | `0`/`false`/`no`/`off` hides the bundled `runner/schedules/` from `runner.executor` |
| `AGENTS_WORKDIR` | unset | Working directory a verb may use (`AGENTS_WORKSPACE_DIR` deprecated alias). Does not confine anything |
| `AGENTS_WORKDIR_LOCK` | off | `1`/`true`/`yes`/`on` refuses a verb working directory outside the workspace root |
| `AGENTS_WORKDIR_ALLOW` | unset | Extra allowed roots, separated by the OS path separator |

Configuration rule: one variable carries one decision. A value never implies enforcement; enforcement has its own switch, and restrictive switches default to off. Booleans accept `1`/`true`/`yes`/`on`; lists use the OS path separator.

## External MCP client

`<host>/mcp.json` (override `AGENTS_MCP_CONFIG`) uses the Claude/Cursor `mcpServers` shape, plus optional `allow` / `deny` globs. `${ENV_VAR}` expands in commands, args, env, urls, and headers. See `mcp.client.json.example`.

Each server tool is a catalog module `mcp.<server>.<tool>` (`kind: mcp_remote`) with the server's `inputSchema`. Side effects follow `side_effects`, then `mutates`, then `readOnlyHint`. Anything without those fields is a mutator for the approval gate. Hand-written modules of the same name win.

The loop process is new every turn. Schemas are cached for `AGENTS_MCP_CACHE_SEC` (default 300) in `AGENTS_MCP_CACHE_FILE` (default `<host>/cache/mcp-tools-cache.json`, alias `AGENTS_MCP_CACHE`). The resolved module catalog is likewise snapshot-cached for `AGENTS_CATALOG_CACHE_SEC` (default 300) in `<host>/cache/catalog-cache[-<ws>].json`; module-manifest, MCP-config, `active_skills.json`, and probed-package mtimes invalidate it. A warm snapshot performs no help-json or MCP server discovery during prompt assembly. `AGENTS_MCP_CONNECT_TIMEOUT` (default 10 s) bounds each listing or call session, connect included. Each call connects, initializes, calls one tool, and disconnects (stdio, streamable HTTP, or SSE). Install the SDK with `pip install "agents-harness[mcp]"`. OAuth is out of scope.

## MCP Server Integration

To use the harness as an MCP server for Claude, Cursor, or Antigravity:

```json
{
  "mcpServers": {
    "agents-harness": {
      "command": "python",
      "args": ["-m", "runner.mcp_server"]
    }
  }
}
```

Exposes:
- `list_catalog`: List Cordis job modules available on this machine.
- `load_schema`: Load parameter schema for a catalog module.
- `call_job`: Safely execute a catalog module by name (unknown names fail closed).

---

## Tests

```bash
# Validate manifests
python -m runner.executor --validate

# Run test suite
python -m unittest discover tests
```

---

## License

MIT. See [LICENSE](LICENSE).
