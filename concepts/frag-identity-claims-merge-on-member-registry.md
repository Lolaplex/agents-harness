---
type: belief
id: frag-identity-claims-merge-on-member-registry
provenance: SigmaNAS data/.agents/users.json was hand-maintained (u_fabian, discord:probe_xyz debris) while members.json stayed unauthored on the default workspace
ts: 2026-12-22
---

# Identity claims merge on the member registry, not local mints

`users.json` is a host-local alias→uid index — a resolution cache, not
an identity document. When it is treated as the identity surface,
humans end up editing it by hand (SigmaNAS's `u_fabian` binds discord +
telegram; test aliases like `discord:123` accumulate beside it). The
designed merge surface is `members.json`: a synced per-workspace roster
where `known_as` bindings carry the portable claim
(provider → subject → optional display/proof/revocation).

The shape that makes federation work: a channel adapter observes a
verified subject once (`telegram:8315191211` really is the Telegram
sender — proof = channel-verified) and upserts a `known_as` claim.
Sync merges the roster; the unique-active check refuses two members
claiming the same subject loudly instead of letting aliases drift.
Each host then mints its own `u_` lazily — resolution is local, claims
are shared, and `user_id` on the member row is the deliberate,
auditable link between them.

DID is the higher-order key: `did:web` envelopes
(`did_web_known_as_envelope`) turn asserted claims into portable proofs
for the lanes that need evidence rather than convention. mutable
presentation fields (username, display_name, server_nick) are claims
about *presentation*, never identity evidence — the schema already
enforces that separation; callers must not collapse it.
