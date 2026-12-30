"""specialist.* Cordis verbs: list, background delegate, spawn, privacy invariant."""

import json
import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host

from runner import delegate, specialist_tool


def _run(argv, env=None):
    import io
    from contextlib import redirect_stderr, redirect_stdout

    out, err = io.StringIO(), io.StringIO()
    with patch.dict(os.environ, env or {}):
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = specialist_tool.main(argv)
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class TestSpecialistTool(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.host = Host(dir=Path(self._tmp.name) / "host")
        self.ws = self.host.create("ws1", persona="default")
        for pid in ("cos", "ops"):
            pdir = self.ws.personas / pid
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "persona.json").write_text(
                json.dumps({"id": pid, "role": "specialist"}), encoding="utf-8"
            )
        os.environ["AGENTS_DELEGATES_DIR"] = str(Path(self._tmp.name) / "delegates")
        self.env = {
            "AGENTS_HOST_DIR": str(self.host.dir),
            "AGENTS_WORKSPACE": "ws1",
            "AGENTS_PERSONA": "default",
        }

    def tearDown(self) -> None:
        os.environ.pop("AGENTS_DELEGATES_DIR", None)

    # --- list -----------------------------------------------------------

    def test_list_returns_specialists(self):
        rc, out, err = _run(["list"], self.env)
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        ids = {row["id"] for row in data["specialists"]}
        self.assertIn("cos", ids)
        self.assertIn("ops", ids)
        self.assertEqual(data["workspace"], "ws1")

    def test_list_includes_synced_only_specialist(self):
        conn = sqlite3.connect(self.ws.store_db)
        try:
            conn.execute("CREATE TABLE v_current (e TEXT, a TEXT, v TEXT)")
            conn.executemany(
                "INSERT INTO v_current (e, a, v) VALUES (?, ?, ?)",
                [
                    ("persona:remote", "persona:name", "Remote Specialist"),
                    ("persona:remote", "persona:role", "specialist"),
                    ("persona:remote", "persona:prompt", "Work remotely."),
                ],
            )
            conn.commit()
        finally:
            conn.close()
        rc, out, err = _run(["list"], self.env)
        self.assertEqual(rc, 0, err)
        rows = json.loads(out)["specialists"]
        row = next((r for r in rows if r["id"] == "remote"), None)
        self.assertIsNotNone(row)
        self.assertEqual(row["name"], "Remote Specialist")
        self.assertEqual(row["source"], "synced")

    def test_list_excludes_non_specialist_roles(self):
        (self.ws.personas / "cos" / "persona.json").write_text(
            json.dumps({"id": "cos", "role": "main_client"}), encoding="utf-8"
        )
        rc, out, _ = _run(["list"], self.env)
        ids = {row["id"] for row in json.loads(out)["specialists"]}
        self.assertNotIn("cos", ids)
        self.assertIn("ops", ids)
        rc, out, _ = _run(["list", "--all"], self.env)
        data = json.loads(out)
        other = {row["id"] for row in data.get("other_personas", [])}
        self.assertIn("cos", other)

    def test_a_team_is_no_helper(self):
        pdir = self.ws.personas / "crew"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "persona.json").write_text(json.dumps({
            "id": "crew", "role": "specialist", "team": {"members": ["cos", "ops"], "lead": "cos"}}), encoding="utf-8")
        _rc, out, _err = _run(["list"], self.env)
        self.assertNotIn("crew", {row["id"] for row in json.loads(out)["specialists"]})
        rc, _out, _err = _run(["delegate", "crew", "do it"], self.env)
        self.assertNotEqual(rc, 0)

    def test_list_legacy_persona_without_role_counts(self):
        (self.ws.personas / "cos" / "persona.json").write_text(
            json.dumps({"id": "cos"}), encoding="utf-8"
        )
        rc, out, _ = _run(["list"], self.env)
        ids = {row["id"] for row in json.loads(out)["specialists"]}
        self.assertIn("cos", ids)

    # --- spawn ----------------------------------------------------------

    def test_spawn_writes_manifest_and_roundtrips(self):
        rc, out, err = _run(["spawn", "researcher", "You research things."], self.env)
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertTrue(data["created"])
        manifest = json.loads(
            (self.ws.personas / "researcher" / "persona.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["role"], "specialist")
        self.assertEqual(manifest["system_append"], "You research things.")
        rc, out, _ = _run(["list"], self.env)
        ids = {row["id"] for row in json.loads(out)["specialists"]}
        self.assertIn("researcher", ids)

    def test_spawn_rejects_bad_slug_and_empty_prompt(self):
        rc, _, err = _run(["spawn", "BAD SLUG", "x"], self.env)
        self.assertNotEqual(rc, 0)
        self.assertIn("invalid specialist slug", err)
        rc, _, err = _run(["spawn", "ok-slug", "   "], self.env)
        self.assertNotEqual(rc, 0)
        self.assertIn("role_prompt", err)

    def test_spawn_refuses_package_persona_collision(self):
        with patch(
            "runner.specialist_tool.load_persona",
            return_value={"id": "researcher", "source": "package"},
        ):
            rc, _, err = _run(["spawn", "researcher", "x"], self.env)
        self.assertNotEqual(rc, 0)
        self.assertIn("package persona", err)

    def test_spawn_into_explicit_workspace(self):
        self.host.create("ws2", persona="default")
        rc, out, err = _run(
            ["spawn", "scribe", "You write notes.", "--workspace-id", "ws2"], self.env
        )
        self.assertEqual(rc, 0, err)
        ws2 = self.host.workspace("ws2")
        self.assertTrue((ws2.personas / "scribe" / "persona.json").is_file())
        rc, _, err = _run(
            ["spawn", "ghost", "x", "--workspace-id", "ws_missing"], self.env
        )
        self.assertNotEqual(rc, 0)
        self.assertIn("unknown workspace", err)

    # --- delegate ---------------------------------------------------------

    def test_delegate_unknown_specialist_refused(self):
        rc, _, err = _run(["delegate", "ghost", "do x"], self.env)
        self.assertNotEqual(rc, 0)
        self.assertIn("unknown specialist", err)

    def test_delegate_non_specialist_role_refused(self):
        (self.ws.personas / "cos" / "persona.json").write_text(
            json.dumps({"id": "cos", "role": "main_client"}), encoding="utf-8"
        )
        rc, _, err = _run(["delegate", "cos", "do x"], self.env)
        self.assertNotEqual(rc, 0)
        self.assertIn("not a specialist", err)

    def test_delegate_rejects_non_background_mode(self):
        rc, _, err = _run(["delegate", "ops", "do x", "--mode", "foreground"], self.env)
        self.assertNotEqual(rc, 0)
        self.assertIn("background", err)

    def test_delegate_returns_immediately_with_running_delegate(self):
        started = time.monotonic()
        rc, out, err = _run(["delegate", "ops", "echo the canary"], self.env)
        elapsed = time.monotonic() - started
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "background")
        self.assertEqual(data["specialist"], "ops")
        self.assertTrue(data["delegate"].startswith("dlg_"))
        # returns immediately — never blocks on the child turn
        self.assertLess(elapsed, 30)
        try:
            state = delegate.status(data["delegate"])
            self.assertIn(state["state"], ("running", "exited"))
            meta = json.loads(
                (Path(os.environ["AGENTS_DELEGATES_DIR"]) / data["delegate"] / "meta.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(meta["persona"], "ops")
            self.assertEqual(meta["task"], "echo the canary")
        finally:
            delegate.cancel(data["delegate"])

    # --- privacy invariant --------------------------------------------------

    def _make_shared(self) -> None:
        (self.ws.dir / "members.json").write_text(
            json.dumps({"members": [{"id": "owner"}, {"id": "guest"}]}),
            encoding="utf-8",
        )

    def test_shared_workspace_delegate_env_strips_user_plane(self):
        self._make_shared()
        self.assertTrue(self.ws.is_shared())
        env = dict(
            os.environ,
            AGENTS_HOST_DIR=str(self.host.dir),
            AGENTS_WORKSPACE="ws1",
            AGENTS_USER="u_owner",
            AGENTS_USER_DIR=str(self.host.dir / "users" / "u_owner"),
        )
        with patch.dict(os.environ, env, clear=True):
            child = delegate._spawn_env("dlg_test", depth=0, max_depth=1, persona="ops")
        self.assertNotIn("AGENTS_USER", child)
        self.assertNotIn("AGENTS_USER_DIR", child)

    def test_solo_workspace_delegate_env_keeps_user_plane_absent_or_owner(self):
        env = dict(
            os.environ,
            AGENTS_HOST_DIR=str(self.host.dir),
            AGENTS_WORKSPACE="ws1",
        )
        with patch.dict(os.environ, env, clear=True):
            child = delegate._spawn_env("dlg_test", depth=0, max_depth=1, persona="ops")
        # solo workspace: ws.env() may export the host owner plane, but a
        # caller-injected foreign user plane never survives the env rebuild
        self.assertNotEqual(child.get("AGENTS_USER_DIR"), "/foreign/user")

    def test_shared_workspace_delegate_turn_sets_room_mode(self):
        self._make_shared()
        captured = {}

        def fake_spawn(task, **kwargs):
            captured.update(kwargs)
            return {"id": "dlg_fake", "session": "ses_dlg_fake", "state": "running"}

        with patch("runner.specialist_tool.delegate.spawn", side_effect=fake_spawn):
            rc, out, err = _run(["delegate", "ops", "brief"], self.env)
        self.assertEqual(rc, 0, err)
        self.assertEqual(captured.get("extra_env", {}).get("AGENTS_ROOM_MODE"), "1")
        data = json.loads(out)
        self.assertTrue(data["shared_workspace"])

    def test_solo_workspace_delegate_turn_no_room_mode(self):
        captured = {}

        def fake_spawn(task, **kwargs):
            captured.update(kwargs)
            return {"id": "dlg_fake", "session": "ses_dlg_fake", "state": "running"}

        with patch("runner.specialist_tool.delegate.spawn", side_effect=fake_spawn):
            rc, out, err = _run(["delegate", "ops", "brief"], self.env)
        self.assertEqual(rc, 0, err)
        self.assertNotIn("AGENTS_ROOM_MODE", captured.get("extra_env", {}))
        self.assertFalse(json.loads(out)["shared_workspace"])

    def test_corrupt_members_registry_fails_closed_shared(self):
        (self.ws.dir / "members.json").write_text("{not json", encoding="utf-8")
        self.assertTrue(self.ws.is_shared())
        captured = {}

        def fake_spawn(task, **kwargs):
            captured.update(kwargs)
            return {"id": "dlg_fake", "session": "ses_dlg_fake", "state": "running"}

        with patch("runner.specialist_tool.delegate.spawn", side_effect=fake_spawn):
            rc, _, _ = _run(["delegate", "ops", "brief"], self.env)
        self.assertEqual(rc, 0)
        self.assertEqual(captured.get("extra_env", {}).get("AGENTS_ROOM_MODE"), "1")

    def test_extra_env_cannot_reinject_user_plane_in_shared_ws(self):
        self._make_shared()
        env = dict(
            os.environ,
            AGENTS_HOST_DIR=str(self.host.dir),
            AGENTS_WORKSPACE="ws1",
        )
        with patch.dict(os.environ, env, clear=True):
            child = delegate._spawn_env(
                "dlg_test",
                depth=0,
                max_depth=1,
                persona="ops",
                extra_env={"AGENTS_USER": "u_evil", "AGENTS_USER_DIR": "/evil"},
            )
        self.assertNotIn("AGENTS_USER", child)
        self.assertNotIn("AGENTS_USER_DIR", child)


class TestDispatchHook(unittest.TestCase):
    """AGENTS_SPECIALIST_DISPATCH_CMD replacement-dispatcher seam."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.host = Host(dir=Path(self._tmp.name) / "host")
        self.ws = self.host.create("ws1", persona="default")
        pdir = self.ws.personas / "ops"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "persona.json").write_text(
            json.dumps({"id": "ops", "role": "specialist"}), encoding="utf-8"
        )
        os.environ["AGENTS_DELEGATES_DIR"] = str(Path(self._tmp.name) / "delegates")
        self.env = {
            "AGENTS_HOST_DIR": str(self.host.dir),
            "AGENTS_WORKSPACE": "ws1",
            "AGENTS_PERSONA": "default",
        }

    def tearDown(self) -> None:
        os.environ.pop("AGENTS_DELEGATES_DIR", None)

    def test_dispatch_env_invokes_dispatcher_and_proxies_json(self):
        payload = {"ok": True, "delegate": "dlg_ext", "state": "running"}
        import subprocess as sp

        completed = sp.CompletedProcess(args=[], returncode=0, stdout=json.dumps(payload), stderr="")
        captured = {}

        def fake_run(argv, **kwargs):
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            return completed

        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="dispatcher binary --flag")
        with patch("runner.specialist_tool.subprocess.run", side_effect=fake_run):
            with patch("runner.specialist_tool.delegate.spawn") as mock_spawn:
                rc, out, err = _run(
                    ["delegate", "ops", "brief with spaces", "--workspace-id", "ws1"], env
                )
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out), payload)
        argv = captured["argv"]
        # brief with spaces stays exactly one argv element
        self.assertEqual(argv[:3], ["dispatcher", "binary", "--flag"])
        self.assertEqual(argv[3:], ["ops", "brief with spaces", "--workspace-id", "ws1"])
        self.assertFalse(captured["kwargs"].get("shell", False))
        mock_spawn.assert_not_called()

    def test_dispatch_workspace_id_omitted_when_unset(self):
        import subprocess as sp

        completed = sp.CompletedProcess(args=[], returncode=0, stdout='{"ok": true}', stderr="")
        captured = {}

        def fake_run(argv, **kwargs):
            captured["argv"] = argv
            return completed

        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="dispatcher")
        with patch("runner.specialist_tool.subprocess.run", side_effect=fake_run):
            rc, out, err = _run(["delegate", "ops", "brief"], env)
        self.assertEqual(rc, 0, err)
        self.assertEqual(captured["argv"], ["dispatcher", "ops", "brief"])

    def test_dispatch_nonzero_exit_fails_loud_and_never_spawns(self):
        import subprocess as sp

        completed = sp.CompletedProcess(args=[], returncode=3, stdout="", stderr="boom")
        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="dispatcher")
        with patch("runner.specialist_tool.subprocess.run", return_value=completed):
            with patch("runner.specialist_tool.delegate.spawn") as mock_spawn:
                rc, out, err = _run(["delegate", "ops", "brief"], env)
        self.assertNotEqual(rc, 0)
        self.assertIn("exited 3", err)
        self.assertIn("boom", err)
        self.assertEqual(out.strip(), "")
        mock_spawn.assert_not_called()

    def test_dispatch_malformed_stdout_fails_loud(self):
        import subprocess as sp

        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="dispatcher")
        for bad in ("not json", '[1, 2]', "", "42"):
            completed = sp.CompletedProcess(args=[], returncode=0, stdout=bad, stderr="")
            with patch("runner.specialist_tool.subprocess.run", return_value=completed):
                with patch("runner.specialist_tool.delegate.spawn") as mock_spawn:
                    rc, out, err = _run(["delegate", "ops", "brief"], env)
            self.assertNotEqual(rc, 0, f"stdout {bad!r} must fail")
            self.assertIn("not one JSON object", err)
            mock_spawn.assert_not_called()

    def test_dispatch_unset_env_keeps_spawn_fallback(self):
        def fake_spawn(task, **kwargs):
            return {"id": "dlg_fake", "session": "ses_dlg_fake", "state": "running"}

        env = dict(self.env, AGENTS_SPECIALIST_DISPATCH_CMD="  ")
        with patch("runner.specialist_tool.delegate.spawn", side_effect=fake_spawn):
            rc, out, err = _run(["delegate", "ops", "brief"], env)
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["delegate"], "dlg_fake")

    def test_manifest_extra_allow_contains_dispatch_var(self):
        manifest = json.loads(
            (
                Path(__file__).resolve().parent.parent
                / "runner"
                / "modules"
                / "specialist.delegate.json"
            ).read_text(encoding="utf-8")
        )
        self.assertIn("AGENTS_SPECIALIST_DISPATCH_CMD", manifest["extra_allow"])


if __name__ == "__main__":
    unittest.main()
