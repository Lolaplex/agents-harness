"""Tool calls with every declared field reach the persona CLI intact, and a
turn started by another turn keeps its model."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from runner import delegate, persona_tool
from runner.cordis_tools import _arguments_to_argv

MODULES = Path(persona_tool.__file__).parent / "modules"
CASES = {
    "ask": {"to": "qa", "prompt": "-wie geht's?", "timeout": 120},
    "send": {"to": "qa", "body": "hi", "conversation": "c", "parent": "p", "kind": "note"},
    "handoff": {"to": "qa", "task_id": "t", "title": "x", "note": "n", "wake": True},
    "inbox": {"persona": "qa", "status": "open"},
    "list": {},
}


@pytest.mark.parametrize("command", sorted(CASES))
def test_declared_arguments_parse(command, monkeypatch):
    mod = json.loads((MODULES / f"persona.{command}.json").read_text("utf-8"))
    sent = dict(CASES[command])
    if command == "ask":
        sent["prompt"] = sent["prompt"].lstrip("-")
    assert set(sent) == set(mod["parameters"]["properties"])
    got = {}
    monkeypatch.setattr(persona_tool, f"cmd_{command}", lambda args: got.update(vars(args)) or 0)
    assert persona_tool.main(_arguments_to_argv(mod, sent)) == 0
    assert {key: got[key] or got.get(f"{key}_flag") for key in sent} == sent


def test_topics_are_findable():
    for name in ("create", "list", "assign"):
        text = json.loads((MODULES / f"mission.{name}.json").read_text("utf-8"))["rests_on"].lower()
        assert "topic" in text and "thema" in text


@pytest.mark.parametrize("pick,expected", [
    ({}, ("openrouter", "deepseek/x", "high")),
    ({"provider": "echo"}, ("echo", "", "high")),
    ({"model": "other"}, ("openrouter", "other", "high")),
])
def test_child_turn_inherits_model(tmp_path, monkeypatch, pick, expected):
    monkeypatch.setenv("AGENTS_TURN_PROVIDER", "openrouter")
    monkeypatch.setenv("AGENTS_TURN_MODEL", "deepseek/x")
    monkeypatch.setenv("AGENTS_TURN_REASONING", "high")
    monkeypatch.setattr(delegate, "_depth", lambda: 0)
    monkeypatch.setattr(delegate, "_root", lambda: tmp_path)
    monkeypatch.setattr(delegate, "_recompute_ledger", lambda: None)
    monkeypatch.setattr(delegate, "_spawn_env", lambda *a, **k: {})
    monkeypatch.setattr(delegate, "bind_parent_session", lambda: None)

    class Proc:
        pid = 1

    monkeypatch.setattr(delegate.subprocess, "Popen", lambda *a, **k: Proc())
    spawned = delegate.spawn("aufgabe", **pick)
    meta = json.loads((tmp_path / spawned["id"] / "meta.json").read_text("utf-8"))
    assert (meta["provider"], meta["model"], meta["reasoning"]) == expected
