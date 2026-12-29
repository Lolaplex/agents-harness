"""Google shows its thinking only when asked, and marks it inside the answer."""

from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message

import pytest

from runner import providers
from runner.providers import CompletionRequest, OpenAICompatProvider


def _delta(text, google=None):
    delta = {"content": text}
    if google:
        delta["extra_content"] = {"google": google}
    return "data: " + json.dumps({"choices": [{"delta": delta}]})


def _read(lines):
    said, thought = [], []
    text, _tools, _meta = providers.consume_sse(
        lines, on_delta=said.append, on_thought=thought.append, thought_tags=True)
    return text, "".join(said), "".join(thought)


def test_marked_parts_are_thinking_and_not_the_answer():
    assert _read([
        _delta("<thought>first", {"thought": True}), _delta(" second", {"thought": True}),
        _delta("</thought>Hello"), _delta(" there"),
    ]) == ("Hello there", "Hello there", "first second")


def test_tags_split_over_pieces_are_understood():
    assert _read([_delta("<tho"), _delta("ught>why</th"), _delta("ought>Answer with <b"), _delta(">")]) == (
        "Answer with <b>", "Answer with <b>", "why")


def test_a_tag_later_in_the_answer_is_text():
    assert _read([_delta("Use "), _delta("<thought>x</thought>")])[0] == "Use <thought>x</thought>"
    assert _read([_delta("<t")]) == ("<t", "<t", "")


class _Stream(io.BytesIO):
    headers = Message()

    def __exit__(self, *_a):
        return None


_Stream.headers["Content-Type"] = "text/event-stream"


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    bodies, refuse = [], []

    def opened(req, *_a, **_k):
        bodies.append(json.loads(req.data))
        if refuse:
            raise urllib.error.HTTPError(req.full_url, 400, "bad", Message(), io.BytesIO(refuse.pop()))
        return _Stream((_delta("ok") + "\n").encode())

    monkeypatch.setattr(providers, "_open_with_retry", opened)
    manifest = providers.find_provider("gemini")

    def run(model, error=None, **extra):
        bodies.clear()
        refuse[:] = [error] if error else []
        result = OpenAICompatProvider(manifest).complete(
            CompletionRequest(messages=[{"role": "user", "content": "x"}], model=model, extra=extra))
        assert result.text == "ok"
        return bodies

    return run


def _config(body):
    assert "reasoning" not in body
    return body["extra_body"]["google"]["thinking_config"]


def test_thinking_is_asked_for_and_the_level_reaches_google(ask):
    assert _config(ask("gemini-4-neon")[0]) == {"include_thoughts": True}
    high, off = {"enabled": True, "effort": "high"}, {"enabled": False}
    assert _config(ask("models/gemini-3-flash", reasoning=high)[0]) == {"include_thoughts": True, "thinking_level": "high"}
    assert _config(ask("gemini-2.5-flash", reasoning=high)[0]) == {"include_thoughts": True, "thinking_budget": 24576}
    assert _config(ask("gemini-2.5-flash", reasoning=off)[0]) == {"thinking_budget": 0}
    assert _config(ask("gemini-3-flash", reasoning=off)[0]) == {"thinking_level": "low"}


def test_a_model_that_cannot_think_still_answers(ask):
    bodies = ask("gemma-3", error=b"Thinking is not enabled for this model")
    assert "extra_body" in bodies[0] and "extra_body" not in bodies[1]


def test_a_long_silence_while_thinking_is_no_failure():
    manifest = providers.find_provider("gemini")
    assert manifest["idle_sec"] >= 120 and manifest["first_byte_sec"] >= 180
