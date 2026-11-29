---
type: belief
id: frag-room-privacy-projection-fails-closed
provenance: multi-user chat wave 3 harness contract
ts: 2026-11-29T20:35:00Z
---

A shared room prompt is a sanitized projection, never a window into one
member's host-local private context.

Canonical traces may carry complete provenance — conversation, actor,
platform message id, delivery kind — because they are the audit log. The
model-facing projection is a different artifact and must fail closed: in
`room_mode` the loop suppresses `USER.md` profile fields, aliases,
timezone, and private recall providers, then adds only sanitized speaker
labels. If a room actor cannot be named safely, the label is an opaque
member pseudonym rather than a raw provider id.

The same separation governs room-adjacent channels. Steering rows enter
only through the host-owned `AGENTS_STEER_FILE` and are recorded as
first-party steering events before they influence the next completion
round. Expressive reactions are output directives in the loop trailer,
never control messages and never a reason to emit an empty assistant
bubble. Approval routing uses the host-selected `{chat_target}`; the
untrusted sender identity can name a person, but it cannot redirect the
room.
