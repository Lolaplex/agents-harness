"""How a channel shows generation. The HTTP side always streams.

TTY can write tokens. Telegram and other push channels buffer the answer and
only ack that the prompt was received (thinking / typing).
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, TextIO

SIDEBAND_PREFIX = "__KLANKER_EVT__ "

BUFFERED_CHANNELS = frozenset({"telegram", "http", "gateway"})
STREAM_OK_CHANNELS = frozenset({"local", "cli", "tty"})


def _suffix_prefix_len(text: str, prefix: str) -> int:
    """Length of the longest proper text suffix that can start ``prefix``."""
    for size in range(min(len(text), len(prefix) - 1), 0, -1):
        if text.endswith(prefix[:size]):
            return size
    return 0


class ReactionStreamFilter:
    """Streaming suppressor for machine-readable reaction directive blocks.

    Only bytes that end inside a possible opening tag are held back; ordinary
    text is emitted immediately. Incomplete opening markup is released by
    ``flush`` so non-tag text cannot disappear at the end of a generation.
    """

    OPEN_TAG = "<agents-reactions>"
    CLOSE_TAG = "</agents-reactions>"

    def __init__(self, emit: Callable[[str], None]):
        self._emit = emit
        self._buf = ""
        self._suppressing = False

    def feed(self, piece: str) -> None:
        if not piece:
            return
        self._buf += piece
        self._drain(final=False)

    def flush(self) -> None:
        self._drain(final=True)
        self._buf = ""
        self._suppressing = False

    def _drain(self, *, final: bool) -> None:
        buf = self._buf
        pos = 0
        while pos < len(buf):
            lower = buf[pos:].lower()
            if self._suppressing:
                close_at = lower.find(self.CLOSE_TAG)
                if close_at < 0:
                    keep = 0 if final else _suffix_prefix_len(lower, self.CLOSE_TAG)
                    self._buf = buf[len(buf) - keep :] if keep else ""
                    return
                pos += close_at + len(self.CLOSE_TAG)
                self._suppressing = False
                continue

            open_at = lower.find(self.OPEN_TAG)
            if open_at < 0:
                keep = 0 if final else _suffix_prefix_len(lower, self.OPEN_TAG)
                end = len(buf) - keep
                if end > pos:
                    self._emit(buf[pos:end])
                self._buf = buf[end:] if keep else ""
                return
            if open_at:
                self._emit(buf[pos : pos + open_at])
            pos += open_at + len(self.OPEN_TAG)
            self._suppressing = True
        self._buf = ""


class ReactionDeltaSink:
    """Callable stream delta sink with an end-of-generation flush boundary."""

    def __init__(self, write: Callable[[str], None]):
        self._filter = ReactionStreamFilter(write)

    def __call__(self, piece: str) -> None:
        self._filter.feed(piece)

    def flush(self) -> None:
        self._filter.flush()


def emit_sideband(
    event_type: str,
    stream: TextIO | None = None,
    **fields: Any,
) -> None:
    """Emit one newline-terminated JSON sideband event for relay/web consumers."""
    target = stream if stream is not None else sys.stderr
    payload = {"type": event_type, **fields}
    target.write(f"{SIDEBAND_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
    target.flush()


def delivery_for(channel: str, *, stdout_tty: bool | None = None, override: str = "") -> str:
    """Return 'buffered' or 'stream'."""
    if override in ("buffered", "stream"):
        return override
    ch = (channel or "").strip().lower()
    if ch in BUFFERED_CHANNELS:
        return "buffered"
    tty = sys.stdout.isatty() if stdout_tty is None else stdout_tty
    if ch in STREAM_OK_CHANNELS and tty:
        return "stream"
    return "buffered"


def bind_delivery(
    channel: str,
    *,
    override: str = "",
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    stdout_tty: bool | None = None,
) -> tuple[str, Callable[[str], None] | None, Callable[[str], None] | None, Callable[[str], None] | None, Callable[[str], None]]:
    """status, delta, thought, emit for one request.

    status: prompt received, generation ongoing (stderr, one line each).
    delta: tokens, only when delivery is stream (stdout, no newline).
    thought: model reasoning chunks (stderr, raw, no newline) — stderr is
    the thought channel for ACP/relay consumers.
    emit: final buffered answer (stdout). Stream delivery only ends the line.
    """
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    mode = delivery_for(channel, stdout_tty=stdout_tty, override=override)
    def on_status(text: str) -> None:
        msg = (text or "thinking...").strip()
        if msg:
            print(msg, file=err, flush=True)

    def on_thought(piece: str) -> None:
        if piece:
            emit_sideband("thought", err, text=piece)

    on_delta: Callable[[str], None] | None = None
    if mode == "stream":

        def write_piece(piece: str) -> None:
            out.write(piece)
            out.flush()

        reaction_sink = ReactionDeltaSink(write_piece)
        on_delta = reaction_sink

        def emit(_text: str) -> None:
            reaction_sink.flush()
            out.write("\n")
            out.flush()

    else:

        def emit(text: str) -> None:
            if text:
                print(text, file=out, flush=True)

    return mode, on_status, on_delta, on_thought, emit
