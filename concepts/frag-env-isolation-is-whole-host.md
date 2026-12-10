---
type: belief
id: frag-env-isolation-is-whole-host
provenance: pytest suite polluting ~/.agents/agents.json — test_executor tests redirected AGENTS_WORKSPACES_DIR to tmpdir while AGENTS_HOST_DIR stayed real; Workspace.from_env() minted an entry ws into tmp and recorded default_workspace in the real agents.json, leaving a dangling pointer that failed every subsequent bare from_env()
ts: 2026-12-10
---

# Env isolation is whole-host or nothing

`AGENTS_WORKSPACES_DIR` redirects only where workspace *dirs* live; host
config (`agents.json`, `host_id`, `default_workspace`) still resolves
against `AGENTS_HOST_DIR`. A test that overrides the workspaces dir while
leaving the host dir real splits one host across two roots — and any code
path that writes host config (entry-workspace minting records
`default_workspace`; host-id minting writes `host_id`) then mutates the
developer's real `~/.agents` while the ws it names dies with the tmpdir.

The observed cascade: one passing test minted `ws_<hex>` into a tmpdir,
recorded it in the real `agents.json`, and the tempdir cleanup deleted the
ws. Every later bare `Workspace.from_env()` raised
"configured default_workspace does not exist" — ~50 downstream failures,
all pointing at the victim, none at the polluter.

The ruling: in tests, either set `AGENTS_HOST_DIR` (sufficient alone —
workspaces live under it) or never leave it real when redirecting
`AGENTS_WORKSPACES_DIR`. `patch.dict(clear=True)` environments get this
for free only if they define `AGENTS_HOST_DIR` themselves; `clear=False`
overrides must carry it explicitly.
