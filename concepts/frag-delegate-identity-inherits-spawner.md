---
type: belief
id: frag-delegate-identity-inherits-spawner
provenance: ~/.agents/users.json audit — 63 delegate:dlg_* uids with no DID, one minted per spawn
ts: 2026-12-22
---

# Delegate identity inherits the spawner

A delegate is an extension of the caller's agency, not a new person.
Every `runner.delegate` spawn used to mint a fresh `u_` user because the
resolved person id never left the parent process: the child loop saw only
the `delegate:dlg_*` alias and `_ensure_user` minted for it. The registry
accumulated orphan rows, provenance fragmented per delegate, and the
user-plane store could never answer "which delegates acted for this
human".

The fix is plumbing, not policy: the turn env exports the resolved uid
(`AGENTS_RESOLVED_USER_ID`), `spawn()` records it in the delegate meta,
and the supervisor argv forwards `--user-id`. `IdentityStore.resolve`
then folds the `delegate:dlg_*` alias into the spawner's `aliases` — the
known_as set — instead of minting.

Binding is to the *uid*, deliberately not the DID: channel-scoped uids
stay distinct, the DID answers "same human" across them, and nested
delegates fold upward automatically because a dlg turn resolves to the
parent uid, which is already the human's.

Open question: whether provenance should distinguish "person acted" from
"delegate acted for person" at the record level. Today a delegate session
is indistinguishable from a first-party turn of the same uid; if that
distinction ever matters, it belongs in the session record, not in a
second uid.
