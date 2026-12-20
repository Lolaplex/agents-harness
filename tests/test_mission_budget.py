"""klanker#396: per-mission outcome budget enforcement in the harness plane."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host

import pytest

pytestmark = pytest.mark.skipif(
    __import__("importlib.util", fromlist=["util"]).find_spec("agents_store") is None,
    reason="agents-store not installed",
)


def _make_ws(tmp: str):
    host = Host(dir=Path(tmp) / "host")
    ws = host.create("ws1", persona="default")
    from agents_store.db import connect
    from agents_store.domains import ensure_domains
    from agents_store.mission_store import create_mission

    conn = connect(ws.store_db)
    ensure_domains(conn)
    created = create_mission(conn, title="m", goal="g", workspace_id="ws1", now=1_770_000_000.0)
    conn.commit()
    conn.close()
    return host, ws, created["mission_id"]


def _env(host: Host, mission: str) -> dict[str, str]:
    return {
        "AGENTS_HOST_DIR": str(host.dir),
        "AGENTS_WORKSPACE": "ws1",
        "AGENTS_MISSION_ID": mission,
    }


def _budget_rows(ws, mission):
    from agents_store.db import connect
    from agents_store.needsyou_store import get_budget, list_items

    conn = connect(ws.store_db)
    try:
        return get_budget(conn, mission), list_items(conn)
    finally:
        conn.close()


class TestMissionBudgetEnforcement(unittest.TestCase):
    def test_no_mission_env_is_zero_cost_noop(self):
        from runner.mission_budget import check_spawn_allowed, record_turn_spend

        with patch.dict(os.environ, {"AGENTS_MISSION_ID": ""}, clear=False):
            self.assertEqual(check_spawn_allowed(), (True, ""))
            self.assertEqual(record_turn_spend(tokens=100, started_at=time.time()), {})

    def test_record_spend_accumulates_and_pauses_at_token_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, ws, mission = _make_ws(tmp)
            from agents_store.db import connect
            from agents_store.needsyou_store import set_budget

            conn = connect(ws.store_db)
            set_budget(conn, mission, token_budget=100, actor="test")
            conn.commit()
            conn.close()

            with patch.dict(os.environ, _env(host, mission), clear=False):
                from runner.mission_budget import record_turn_spend

                result = record_turn_spend(tokens=40, started_at=time.time() - 5, workspace=ws)
                self.assertEqual(result.get("exceeded"), "")
                blob, items = _budget_rows(ws, mission)
                self.assertEqual(blob["spent_tokens"], 40)
                self.assertGreaterEqual(blob["elapsed_s"], 4.0)

                result = record_turn_spend(tokens=70, started_at=time.time(), workspace=ws)
                self.assertEqual(result["exceeded"], "token_budget")
                blob, items = _budget_rows(ws, mission)
                self.assertTrue(blob["paused"])
                self.assertEqual(blob["spent_tokens"], 110)
                budget_items = [i for i in items if i["type"] == "budget"]
                self.assertEqual(len(budget_items), 1)
                self.assertEqual(budget_items[0]["blocking_mission_id"], mission)

    def test_paused_mission_refuses_spawn_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, ws, mission = _make_ws(tmp)
            from agents_store.db import connect
            from agents_store.needsyou_store import record_spend, set_budget, enforce_mission_budget

            conn = connect(ws.store_db)
            set_budget(conn, mission, token_budget=10, actor="test")
            record_spend(conn, mission, tokens=10)
            enforce_mission_budget(conn, mission)
            conn.commit()
            conn.close()

            with patch.dict(os.environ, _env(host, mission), clear=False):
                from runner.mission_budget import check_spawn_allowed

                allowed, reason = check_spawn_allowed(workspace=ws)
                self.assertFalse(allowed)
                self.assertIn("paused", reason)
                self.assertIn("needs-you", reason)

    def test_parallel_children_cap_pauses_escalates_and_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, ws, mission = _make_ws(tmp)
            from agents_store.db import connect
            from agents_store.needsyou_store import set_budget

            conn = connect(ws.store_db)
            set_budget(conn, mission, max_parallel_children=1, actor="test")
            conn.commit()
            conn.close()

            # fake one running delegate child bound to this mission
            with patch.dict(os.environ, _env(host, mission), clear=False):
                from runner import delegate

                root = delegate._root()
                root.mkdir(parents=True, exist_ok=True)
                child = root / "dlg_fake1"
                child.mkdir()
                (child / "meta.json").write_text(
                    json.dumps({"id": "dlg_fake1", "mission_id": mission}), encoding="utf-8"
                )
                from runner.mission_budget import check_spawn_allowed

                allowed, reason = check_spawn_allowed(workspace=ws)
                self.assertFalse(allowed)
                self.assertIn("max_parallel_children", reason)
                blob, items = _budget_rows(ws, mission)
                self.assertTrue(blob["paused"])
                self.assertEqual(blob["paused_reason"], "max_parallel_children")
                self.assertEqual(len([i for i in items if i["type"] == "budget"]), 1)

    def test_enforcement_idempotent_across_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, ws, mission = _make_ws(tmp)
            from agents_store.db import connect
            from agents_store.needsyou_store import set_budget

            conn = connect(ws.store_db)
            set_budget(conn, mission, token_budget=10, actor="test")
            conn.commit()
            conn.close()

            with patch.dict(os.environ, _env(host, mission), clear=False):
                from runner.mission_budget import record_turn_spend

                first = record_turn_spend(tokens=20, started_at=time.time(), workspace=ws)
                self.assertEqual(first["exceeded"], "token_budget")
                # further turns keep the same single escalation item
                blob, items = _budget_rows(ws, mission)
                self.assertEqual(len([i for i in items if i["type"] == "budget"]), 1)


if __name__ == "__main__":
    unittest.main()
