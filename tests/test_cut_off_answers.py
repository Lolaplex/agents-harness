"""A long answer or a big file must not end at our own output limit."""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from runner import loop, providers
from runner.providers import CompletionRequest, CompletionResult, consume_sse


class Model:
    name = "fake"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen = []

    def complete(self, req):
        self.seen.append(req)
        return self.answers.pop(0)


def _cut(text="", calls=None):
    return CompletionResult(text=text, tool_calls=calls, raw={"finish_reason": "length"})


CALL = [{"id": "1", "type": "function", "function": {"name": "call_job", "arguments": "{}"}}]
HALF = [{"id": "1", "type": "function", "function": {"name": "call_job", "arguments": '{"content": "abc'}}]


def _ask(model, **extra):
    return loop._complete_once(model, CompletionRequest(messages=[{"role": "user", "content": "go"}], tools=[{}], extra=extra))


def test_a_cut_text_is_continued_to_one_answer():
    model = Model(_cut("One, two "), CompletionResult(text="and three.", raw={"finish_reason": "stop"}))
    assert _ask(model).text == "One, two and three."
    assert model.seen[1].messages[-2]["content"] == "One, two "
    assert len(model.seen[0].messages) == 1


def test_half_a_tool_call_never_runs():
    model = Model(_cut("I write it.", HALF), CompletionResult(text="", tool_calls=CALL, raw={"finish_reason": "tool_calls"}))
    assert _ask(model).tool_calls == CALL


def test_a_cut_tool_call_inside_the_text_is_not_shown():
    model = Model(_cut("Sure. <\uff5cDSML\uff5c invoke name=x>{ \"content\": \"abc"), CompletionResult(text="Done.", raw={}))
    assert _ask(model).text == "Sure. Done."


def test_it_stops_asking_and_respects_a_limit_the_caller_wanted():
    model = Model(*[_cut("a") for _ in range(9)])
    assert _ask(model).text == "aaaa" and len(model.seen) == 4
    model = Model(_cut("short"))
    assert _ask(model, max_tokens=5).text == "short" and len(model.seen) == 1


def test_the_stream_tells_why_it_ended_and_keeps_the_space_at_the_cut():
    chunk = {"choices": [{"delta": {"content": "One, "}, "finish_reason": "length"}]}
    text, _calls, meta = consume_sse(["data: " + json.dumps(chunk), "data: [DONE]"])
    assert (text, meta["finish_reason"]) == ("One, ", "length")


@pytest.mark.parametrize("code, message, second", [
    (400, "max_tokens is too large: 32000", None),
    (402, "you can only afford 9000 tokens", providers.SMALL_MAX_TOKENS),
])
def test_a_model_that_cannot_give_that_much_still_answers(monkeypatch, code, message, second):
    sent = []

    class Answer(io.BytesIO):
        headers = {"Content-Type": "application/json"}

    def post(request, *_args):
        sent.append(json.loads(request.data).get("max_tokens"))
        if len(sent) == 1:
            raise urllib.error.HTTPError(request.full_url, code, "no", {}, io.BytesIO(message.encode()))
        return Answer(json.dumps({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}).encode())

    monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)
    monkeypatch.setattr(providers, "_open_with_retry", post)
    provider = providers.OpenAICompatProvider({"name": "p", "url": "https://example.com/v1", "api_key": "k", "model": "m"})
    answer = provider.complete(CompletionRequest(messages=[{"role": "user", "content": "x"}], extra={"stream": False}))
    assert answer.text == "hi" and sent == [providers.DEFAULT_MAX_TOKENS, second]
