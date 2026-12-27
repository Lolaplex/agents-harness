"""Specialist provider/model/reasoning/continuation options and manifest contracts."""

import json
import sys
from pathlib import Path

import pytest
from agents_workspace import Host

import runner.mission_tool as mission_tool
from runner import specialist_tool
from runner.cordis_tools import _arguments_to_argv

MODULES = Path(specialist_tool.__file__).parent / "modules"


@pytest.fixture
def ws_env(tmp_path, monkeypatch):
    host = Host(dir=tmp_path / "host")
    ws = host.create("ws1", persona="default")
    for pid in ("cos", "ops"):
        pdir = ws.personas / pid
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "persona.json").write_text(
            json.dumps({"id": pid, "role": "specialist"}), encoding="utf-8"
        )
    monkeypatch.setenv("AGENTS_HOST_DIR", str(host.dir))
    monkeypatch.setenv("AGENTS_WORKSPACE", "ws1")
    monkeypatch.setenv("AGENTS_PERSONA", "default")
    monkeypatch.setenv("AGENTS_DELEGATES_DIR", str(tmp_path / "delegates"))
    monkeypatch.delenv("AGENTS_SPECIALIST_DISPATCH_CMD", raising=False)
    return host, ws, tmp_path


def _run(argv, capsys):
    try:
        rc = specialist_tool.main(argv)
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _fake_dispatcher(tmp_path, monkeypatch):
    script = tmp_path / "fake_dispatcher.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'ok': True, 'argv': sys.argv[1:]}))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "AGENTS_SPECIALIST_DISPATCH_CMD", f'"{sys.executable}" "{script}"'
    )


# 1. delegate option forwarding -------------------------------------------------


def test_external_dispatcher_receives_job_options_in_contract_order(
    ws_env, monkeypatch, capsys
):
    _, _, tmp_path = ws_env
    _fake_dispatcher(tmp_path, monkeypatch)
    monkeypatch.setattr(mission_tool, "require_mission", lambda *a, **k: {"id": "mis_1"})

    rc, out, err = _run(
        [
            "delegate",
            "ops",
            "next brief",
            "--mission-id",
            "mis_1",
            "--title",
            "Ship it",
            "--provider",
            "openrouter",
            "--model",
            "cheap/model",
            "--reasoning",
            "xhigh",
            "--continue-task",
            "task-1",
            "--workspace-id",
            "ws1",
        ],
        capsys,
    )

    assert rc == 0, err
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["argv"] == [
        "ops",
        "next brief",
        "--mission-id",
        "mis_1",
        "--title",
        "Ship it",
        "--provider",
        "openrouter",
        "--model",
        "cheap/model",
        "--reasoning",
        "xhigh",
        "--continue-task",
        "task-1",
        "--workspace-id",
        "ws1",
    ]


def test_external_dispatcher_omits_empty_job_options(ws_env, monkeypatch, capsys):
    _, _, tmp_path = ws_env
    _fake_dispatcher(tmp_path, monkeypatch)

    rc, out, err = _run(["delegate", "ops", "brief"], capsys)

    assert rc == 0, err
    assert json.loads(out)["argv"] == ["ops", "brief"]


def test_builtin_delegate_passes_provider_and_model_to_delegate_spawn(
    ws_env, monkeypatch, capsys
):
    calls = {}

    def fake_spawn(task, **kwargs):
        calls["task"] = task
        calls.update(kwargs)
        return {"id": "dlg_fake", "session": "ses_fake", "state": "running"}

    monkeypatch.setattr(specialist_tool.delegate, "spawn", fake_spawn)
    rc, out, err = _run(
        [
            "delegate",
            "ops",
            "brief",
            "--provider",
            "openrouter",
            "--model",
            "cheap/model",
        ],
        capsys,
    )

    assert rc == 0, err
    assert json.loads(out)["delegate"] == "dlg_fake"
    assert calls["provider"] == "openrouter"
    assert calls["model"] == "cheap/model"


def test_builtin_delegate_loudly_refuses_continue_task(
    ws_env, capsys
):
    rc, out, err = _run(
        ["delegate", "ops", "brief", "--continue-task", "task-1"], capsys
    )
    assert rc != 0
    assert out == ""
    assert "--continue-task needs the klanker dispatcher" in err


def test_builtin_delegate_passes_reasoning(
    ws_env, monkeypatch, capsys
):
    calls = {}

    def fake_spawn(task, *, reasoning="", **kwargs):
        calls["reasoning"] = reasoning
        calls.update(kwargs)
        return {"id": "dlg_fake", "session": "ses_fake", "state": "running"}

    monkeypatch.setattr(specialist_tool.delegate, "spawn", fake_spawn)
    rc, _, err = _run(["delegate", "ops", "brief", "--reasoning", "low"], capsys)

    assert rc == 0, err
    assert calls["reasoning"] == "low"


# 2. list enrichment -------------------------------------------------------------


def test_list_adds_summary_provider_and_model_from_raw_workspace_manifest(
    ws_env, capsys
):
    _, ws, _ = ws_env
    long_line = "x" * 170
    (ws.personas / "ops" / "persona.json").write_text(
        json.dumps(
            {
                "id": "ops",
                "role": "specialist",
                "system_append": f"\n  {long_line}\nsecond line",
                "provider": "openrouter",
                "model": "cheap/model",
            }
        ),
        encoding="utf-8",
    )
    (ws.personas / "cos" / "persona.json").write_text(
        json.dumps(
            {
                "id": "cos",
                "role": "specialist",
                "role_description": "\nFallback role summary\nmore",
            }
        ),
        encoding="utf-8",
    )

    rc, out, err = _run(["list"], capsys)

    assert rc == 0, err
    rows = {row["id"]: row for row in json.loads(out)["specialists"]}
    assert rows["ops"]["summary"] == long_line[:160]
    assert len(rows["ops"]["summary"]) == 160
    assert rows["ops"]["provider"] == "openrouter"
    assert rows["ops"]["model"] == "cheap/model"
    assert rows["cos"]["summary"] == "Fallback role summary"
    assert rows["cos"]["provider"] == ""
    assert rows["cos"]["model"] == ""


# 3. spawn reuse and provider/model persistence ----------------------------------


def test_spawn_writes_provider_model_and_reuses_existing_without_overwrite(
    ws_env, capsys
):
    _, ws, _ = ws_env
    rc, out, err = _run(
        [
            "spawn",
            "researcher",
            "Research the codebase.",
            "--provider",
            "openrouter",
            "--model",
            "cheap/model",
        ],
        capsys,
    )
    assert rc == 0, err
    created = json.loads(out)
    assert created["created"] is True
    assert created["reused"] is False
    path = ws.personas / "researcher" / "persona.json"
    before = path.read_text(encoding="utf-8")
    manifest = json.loads(before)
    assert manifest["provider"] == "openrouter"
    assert manifest["model"] == "cheap/model"

    rc, out, err = _run(
        [
            "spawn",
            "researcher",
            "A different prompt that must not overwrite.",
            "--provider",
            "other",
        ],
        capsys,
    )
    assert rc == 0, err
    reused = json.loads(out)
    assert reused["ok"] is True
    assert reused["specialist"] == "researcher"
    assert reused["created"] is False
    assert reused["reused"] is True
    assert reused["workspace"] == "ws1"
    assert reused["persona_dir"] == str(ws.personas / "researcher")
    assert reused["summary"] == "Research the codebase."
    assert reused["note"] == (
        "this specialist already exists; use it, or change it with specialist.configure"
    )
    assert path.read_text(encoding="utf-8") == before


# 4. configure provider/model -----------------------------------------------------


def test_configure_writes_provider_model_and_inherit_removes_them(ws_env, capsys):
    _, ws, _ = ws_env
    rc, _, err = _run(
        [
            "spawn",
            "researcher",
            "Research the codebase.",
            "--provider",
            "openrouter",
            "--model",
            "cheap/model",
        ],
        capsys,
    )
    assert rc == 0, err

    rc, out, err = _run(
        ["configure", "researcher", "--provider", "local", "--model", "small"],
        capsys,
    )
    assert rc == 0, err
    assert json.loads(out)["configured"] == ["provider", "model"]
    manifest = json.loads((ws.personas / "researcher" / "persona.json").read_text())
    assert manifest["provider"] == "local"
    assert manifest["model"] == "small"

    rc, out, err = _run(
        ["configure", "researcher", "--provider", "inherit", "--model", "inherit"],
        capsys,
    )
    assert rc == 0, err
    assert json.loads(out)["configured"] == ["provider", "model"]
    manifest = json.loads((ws.personas / "researcher" / "persona.json").read_text())
    assert "provider" not in manifest
    assert "model" not in manifest


def test_configure_error_names_provider_and_model(ws_env, capsys):
    rc, _, err = _run(["configure", "ops"], capsys)
    assert rc != 0
    assert "configure needs role_prompt, name, accepts_messages, provider, or model" in err


# 5. manifest/help schemas and snake_case flag mapping -----------------------------

PROVIDER_DESC = "Provider for this job. Leave out to inherit."
MODEL_DESC = "Model for this job. Pick the cheapest that can do it. Leave out to inherit."
REASONING_DESC = "Thinking effort for this job. Leave out to inherit."
CONTINUE_DESC = (
    "Task id of an earlier job of this specialist. It continues with its memory; "
    "task_brief is the next instruction."
)


def _schema_pairs(manifest, command):
    return (
        manifest["commands"][command]["parameters"]["properties"],
        manifest["parameters"]["properties"],
    )


def test_delegate_manifest_declares_job_options_in_command_and_top_level():
    manifest = json.loads((MODULES / "specialist.delegate.json").read_text())
    for props in _schema_pairs(manifest, "delegate"):
        assert props["provider"]["description"] == PROVIDER_DESC
        assert props["model"]["description"] == MODEL_DESC
        assert props["reasoning"]["description"] == REASONING_DESC
        assert props["reasoning"]["enum"] == ["low", "medium", "high", "xhigh", "max"]
        assert props["continue_task"]["description"] == CONTINUE_DESC
    usage = manifest["commands"]["delegate"]["usage"]
    for flag in ("--provider", "--model", "--reasoning", "--continue-task"):
        assert flag in usage


def test_spawn_and_configure_manifests_declare_provider_and_model():
    expected = {
        "specialist.spawn.json": ("spawn", "spawn SLUG ROLE_PROMPT"),
        "specialist.configure.json": ("configure", "configure SLUG"),
    }
    for filename, (command, usage_prefix) in expected.items():
        manifest = json.loads((MODULES / filename).read_text())
        for props in _schema_pairs(manifest, command):
            assert props["provider"]["description"] == PROVIDER_DESC
            assert props["model"]["description"] == MODEL_DESC
        usage = manifest["commands"][command]["usage"]
        assert usage.startswith(usage_prefix)
        assert "--provider" in usage
        assert "--model" in usage


def test_help_json_matches_new_option_schema(capsys):
    rc, out, err = _run(["--help-json"], capsys)
    assert rc == 0, err
    doc = json.loads(out)

    delegate_props = doc["commands"]["delegate"]["parameters"]["properties"]
    assert delegate_props["provider"]["description"] == PROVIDER_DESC
    assert delegate_props["model"]["description"] == MODEL_DESC
    assert delegate_props["reasoning"]["description"] == REASONING_DESC
    assert delegate_props["reasoning"]["enum"] == ["low", "medium", "high", "xhigh", "max"]
    assert delegate_props["continue_task"]["description"] == CONTINUE_DESC
    assert "--continue-task" in doc["commands"]["delegate"]["usage"]

    for command in ("spawn", "configure"):
        props = doc["commands"][command]["parameters"]["properties"]
        assert props["provider"]["description"] == PROVIDER_DESC
        assert props["model"]["description"] == MODEL_DESC
        assert "--provider" in doc["commands"][command]["usage"]
        assert "--model" in doc["commands"][command]["usage"]


def test_snake_case_continue_task_maps_to_cli_flag_like_mission_id():
    manifest = json.loads((MODULES / "specialist.delegate.json").read_text())
    argv = _arguments_to_argv(
        manifest,
        {
            "specialist": "ops",
            "task_brief": "do x",
            "mission_id": "mis_1",
            "provider": "openrouter",
            "model": "cheap/model",
            "reasoning": "low",
            "continue_task": "task-1",
        },
    )
    assert argv == [
        "delegate",
        "ops",
        "do x",
        "--mission-id",
        "mis_1",
        "--provider",
        "openrouter",
        "--model",
        "cheap/model",
        "--reasoning",
        "low",
        "--continue-task",
        "task-1",
    ]
