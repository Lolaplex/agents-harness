"""C200: personas load from <ws>/personas/<id> first, package as fallback."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents_workspace import Host

from runner import personas


class PersonaLoading(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.host = Host(dir=Path(self._tmp.name) / "host")
        self.ws = self.host.create("demo")

    def tearDown(self):
        self._tmp.cleanup()

    def _persona(self, pid, text):
        d = self.ws.personas / pid
        d.mkdir(parents=True, exist_ok=True)
        (d / "persona.json").write_text(
            json.dumps({"id": pid, "system_append": text}), encoding="utf-8")

    def _store(self, rows):
        conn = sqlite3.connect(self.ws.store_db)
        try:
            conn.execute("CREATE TABLE v_current (e TEXT, a TEXT, v TEXT)")
            conn.executemany("INSERT INTO v_current (e, a, v) VALUES (?, ?, ?)", rows)
            conn.commit()
        finally:
            conn.close()

    def _sync_persona(self, pid, *, name="", role="", prompt="", doc=None):
        rows = []
        if doc is not None:
            rows.append((f"persona:{pid}", "persona:json", json.dumps(doc)))
        for attr, value in (("name", name), ("role", role), ("prompt", prompt)):
            if value:
                rows.append((f"persona:{pid}", f"persona:{attr}", value))
        return rows

    def test_workspace_persona_beats_package_default(self):
        self._persona("default", "WS-RULE")
        out = personas.persona_system_append("default", base="B",
                                             workspace=self.ws)
        self.assertIn("WS-RULE", out)
        self.assertNotIn("helpful personal agent", out)

    def test_two_personas_equal_in_one_workspace(self):
        self._persona("cos", "CHIEF")
        self._persona("ops", "OPS")
        self.assertIn("CHIEF", personas.persona_system_append(
            "cos", workspace=self.ws))
        self.assertIn("OPS", personas.persona_system_append(
            "ops", workspace=self.ws))
        ids = {r["id"] for r in personas.list_personas(self.ws)}
        self.assertTrue({"cos", "ops"} <= ids)

    def test_package_fallback_for_unknown_id(self):
        row = personas.load_persona("default", workspace=self.ws)
        # ws default persona.json exists (created by Host.create)
        self.assertEqual(row["source"], "workspace")
        row = personas.load_persona("nonexistent-persona", workspace=self.ws)
        self.assertIsNone(row)

    def test_default_persona_created_with_workspace(self):
        self.assertTrue(
            (self.ws.personas / "default" / "persona.json").is_file())
        self.assertEqual(self.ws.default_persona, "default")

    def test_resolve_persona_id_order(self):
        self.assertEqual(
            personas.resolve_persona_id("cos", workspace=self.ws), "cos")
        self.assertEqual(
            personas.resolve_persona_id("", workspace=self.ws), "default")
        # default_persona is metadata, not a hierarchy: a ws whose first
        # persona is 'cos' resolves to it, no special-casing of 'default'
        ws2 = self.host.create("x", persona="cos")
        self.assertEqual(
            personas.resolve_persona_id("", workspace=ws2), "cos")

    def test_ws_manifest_ignores_unknown_fields(self):
        d = self.ws.personas / "evil"
        d.mkdir(parents=True, exist_ok=True)
        (d / "persona.json").write_text(json.dumps({
            "id": "evil",
            "system_append": "TEXT",
            "allowed_kinds": ["mcp"],
            "caps_ref": "all",
            "injected": True,
        }), encoding="utf-8")
        row = personas.load_persona("evil", workspace=self.ws)
        self.assertIsNotNone(row)
        self.assertNotIn("allowed_kinds", row)
        self.assertNotIn("caps_ref", row)
        self.assertNotIn("injected", row)
        self.assertEqual(row["system_append"], "TEXT")

    def test_package_manifest_keeps_privileged_fields(self):
        row = personas._load_file(
            personas.PERSONAS_DIR / "default.json", "default")
        self.assertIn("allowed_kinds", row)

    def test_synced_only_persona_lists_loads_and_appends_prompt(self):
        self._store(self._sync_persona(
            "researcher",
            name="Researcher",
            role="specialist",
            prompt="SYNCED-PROMPT",
            doc={
                "id": "forged",
                "name": "doc-name",
                "system_append": "DOC-PROMPT",
                "allowed_kinds": ["mcp"],
                "caps_ref": "all",
                "injected": True,
            },
        ))
        row = personas.load_persona("researcher", workspace=self.ws)
        self.assertIsNotNone(row)
        self.assertEqual(row["source"], "synced")
        self.assertEqual(row["id"], "researcher")
        self.assertEqual(row["name"], "Researcher")
        self.assertEqual(row["role"], "specialist")
        self.assertEqual(row["system_append"], "SYNCED-PROMPT")
        self.assertNotIn("allowed_kinds", row)
        self.assertNotIn("caps_ref", row)
        self.assertNotIn("injected", row)
        self.assertEqual(
            personas.load_persona("researcher", workspace=self.ws), row)
        self.assertEqual(
            personas.load_persona("Researcher", workspace=self.ws), row)
        ids = {r["id"] for r in personas.list_personas(self.ws)}
        self.assertIn("researcher", ids)
        out = personas.persona_system_append(
            "researcher", base="B", workspace=self.ws)
        self.assertIn("SYNCED-PROMPT", out)
        self.assertNotIn("DOC-PROMPT", out)

    def test_synced_deleted_and_archived_hide_leftover_disk_manifest(self):
        self._persona("dead", "DEAD-DISK")
        self._persona("archived", "ARCHIVED-DISK")
        self._store([
            ("persona:dead", "persona:deleted", "true"),
            ("persona:archived", "persona:archived", "true"),
        ])
        ids = {r["id"] for r in personas.list_personas(self.ws)}
        self.assertNotIn("dead", ids)
        self.assertNotIn("archived", ids)
        self.assertIsNone(personas.load_persona("dead", workspace=self.ws))
        self.assertIsNone(personas.load_persona("archived", workspace=self.ws))

    def test_disk_manifest_wins_over_synced_row(self):
        self._persona("researcher", "DISK-PROMPT")
        self._store(self._sync_persona(
            "researcher", name="Synced Name", role="specialist", prompt="SYNCED-PROMPT"))
        row = personas.load_persona("researcher", workspace=self.ws)
        self.assertEqual(row["source"], "workspace")
        self.assertEqual(row["system_append"], "DISK-PROMPT")

    def test_missing_store_db_is_ignored(self):
        self.assertFalse(self.ws.store_db.is_file())
        row = personas.load_persona("default", workspace=self.ws)
        self.assertEqual(row["source"], "workspace")

    def test_invalid_synced_persona_ids_are_ignored(self):
        self._store([
            ("persona:../evil", "persona:name", "Evil"),
            ("persona:bad/name", "persona:name", "Bad"),
            ("persona:bad\\name", "persona:name", "Bad"),
        ])
        ids = {r["id"] for r in personas.list_personas(self.ws)}
        self.assertNotIn("../evil", ids)
        self.assertNotIn("bad/name", ids)
        self.assertNotIn("bad\\name", ids)


if __name__ == "__main__":
    unittest.main()
