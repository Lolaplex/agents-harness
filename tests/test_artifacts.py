"""Wave 25-03 artifact store, envelope extraction, and MCP binary preservation."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from agents_workspace import Host

from runner.artifacts import (
    ARTIFACT_MARKER,
    ArtifactError,
    artifact_context,
    artifact_index_path,
    extract_cli_artifacts,
    register_artifact_bytes,
    register_artifact_file,
    store_upload,
)
from runner.executor import execute_job
from runner.mcp_client import ArtifactToolResult, _content_text

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"fixture-png-bytes"


def _host_ws(tmp: str, ws_id: str = "alpha"):
    tmp = str(Path(tmp).resolve())
    host = Host(dir=Path(tmp) / "host")
    ws = host.create(ws_id)
    (ws.dir / "work").mkdir(parents=True, exist_ok=True)
    env = {
        "AGENTS_HOST_DIR": str(host.dir),
        "AGENTS_WORKSPACE": ws_id,
    }
    return host, ws, env


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)
    return path


def _artifact_rows(ws, *, session: str | None = None) -> list[dict]:
    path = artifact_index_path(ws)
    if not path.is_file():
        return []
    rows = list(json.loads(path.read_text(encoding="utf-8"))["artifacts"].values())
    if session is not None:
        rows = [row for row in rows if row.get("session") == session]
    return rows


class TestArtifactStore(unittest.TestCase):
    def test_a_sent_file_is_stored_in_pieces_without_the_cap(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, {"AGENTS_ARTIFACT_MAX_BYTES": "10"}):
            _host, ws, _env = _host_ws(tmp)
            pieces = [b"%PDF-1.7 ", b"x" * 100, b"y" * 100]
            ref = store_upload(iter(pieces), ws=ws, name="../Plan März.pdf", session="ses_1")
            self.assertEqual(
                (ref["name"], ref["mime"], ref["size"], ref["module"], ref["session"]),
                ("Plan März.pdf", "application/pdf", 209, "upload", "ses_1"))
            self.assertEqual((ws.dir / ref["rel_path"]).read_bytes(), b"".join(pieces))
            self.assertEqual(ref["sha256"], hashlib.sha256(b"".join(pieces)).hexdigest())
            index = json.loads(artifact_index_path(ws).read_text(encoding="utf-8"))
            self.assertEqual(index["artifacts"][ref["id"]]["name"], "Plan März.pdf")

    def test_a_broken_off_upload_leaves_nothing(self):
        def broken():
            yield b"half"
            raise OSError("gone")

        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            with self.assertRaises(OSError):
                store_upload(broken(), ws=ws, name="a.txt")
            with self.assertRaises(ArtifactError):
                store_upload(iter([]), ws=ws, name="a.txt")
            self.assertEqual(_artifact_rows(ws), [])
            self.assertEqual(list((ws.dir / "artifacts" / "files").iterdir()), [])

    def test_valid_screenshot_file_registers_exact_ref_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            source = _write_png(ws.dir / "browser" / "shot.png")
            ref = register_artifact_file(
                source,
                ws=ws,
                name="shot.png",
                mime="image/png",
                module="mcp.browser",
                tool="screenshot",
                session="ses_test",
                run="run_test",
            )

            self.assertRegex(ref["id"], r"^art_[0-9a-f]{16}$")
            self.assertEqual(ref["rel_path"], f"artifacts/files/{ref['id']}.png")
            self.assertEqual(ref["name"], "shot.png")
            self.assertEqual(ref["mime"], "image/png")
            self.assertEqual(ref["kind"], "image")
            self.assertEqual(ref["size"], len(PNG_BYTES))
            self.assertEqual(ref["sha256"], hashlib.sha256(PNG_BYTES).hexdigest())
            self.assertEqual(ref["module"], "mcp.browser")
            self.assertEqual(ref["tool"], "screenshot")
            self.assertEqual(ref["session"], "ses_test")
            self.assertEqual(ref["run"], "run_test")
            self.assertTrue((ws.dir / ref["rel_path"]).is_file())
            self.assertEqual((ws.dir / ref["rel_path"]).read_bytes(), PNG_BYTES)

            index = json.loads(artifact_index_path(ws).read_text(encoding="utf-8"))
            self.assertEqual(index["version"], 1)
            self.assertIn(ref["id"], index["artifacts"])
            self.assertEqual(index["artifacts"][ref["id"]]["sha256"], ref["sha256"])
            self.assertEqual(_artifact_rows(ws, session="ses_test")[0]["id"], ref["id"])
            self.assertEqual(_artifact_rows(ws, session="other"), [])

    def test_register_bytes_decodes_base64_and_stores_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            ref = register_artifact_bytes(
                base64.b64encode(PNG_BYTES).decode("ascii"),
                ws=ws,
                name="inline.png",
                mime="image/png",
            )
            self.assertEqual(ref["kind"], "image")
            self.assertEqual((ws.dir / ref["rel_path"]).read_bytes(), PNG_BYTES)

    def test_spoofed_png_extension_does_not_become_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            evil = ws.dir / "work" / "evil.png"
            evil.write_bytes(b"not actually a png")
            ref = register_artifact_file(evil, ws=ws, mime="image/png")
            self.assertNotEqual(ref["mime"], "image/png")
            self.assertEqual(ref["kind"], "file")

    def test_svg_is_never_inline_image_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            svg = ws.dir / "work" / "vector.svg"
            svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
            ref = register_artifact_file(svg, ws=ws)
            self.assertEqual(ref["mime"], "image/svg+xml")
            self.assertEqual(ref["kind"], "file")

    def test_path_outside_allowed_roots_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            outside = _write_png(Path(tmp) / "outside.png")
            with self.assertRaisesRegex(ArtifactError, "outside allowed artifact roots"):
                register_artifact_file(outside, ws=ws)
            self.assertEqual(_artifact_rows(ws), [])

    def test_path_traversal_outside_workspace_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            escaped = ws.dir.parent / "outside.png"
            _write_png(escaped)
            traversal = Path(str(ws.dir / "work") + os.sep + ".." + os.sep + ".." + os.sep + "outside.png")
            with self.assertRaisesRegex(ArtifactError, "outside allowed artifact roots"):
                register_artifact_file(traversal, ws=ws)
            self.assertEqual(_artifact_rows(ws), [])

    def test_denied_paths_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            denied = ws.secrets
            denied.write_bytes(PNG_BYTES)
            with self.assertRaisesRegex(ArtifactError, "denied"):
                register_artifact_file(denied, ws=ws)
            self.assertEqual(_artifact_rows(ws), [])

    def test_size_cap_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            big = ws.dir / "work" / "big.bin"
            big.write_bytes(b"x" * 32)
            with patch.dict(os.environ, {"AGENTS_ARTIFACT_MAX_BYTES": "8"}, clear=False):
                with self.assertRaisesRegex(ArtifactError, "size cap"):
                    register_artifact_file(big, ws=ws)
                with self.assertRaisesRegex(ArtifactError, "size cap"):
                    register_artifact_bytes(b"x" * 32, ws=ws)
            self.assertEqual(_artifact_rows(ws), [])

    def test_cross_workspace_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(dir=Path(tmp) / "host")
            ws_a = host.create("alpha")
            ws_b = host.create("beta")
            (ws_b.dir / "work").mkdir(parents=True, exist_ok=True)
            foreign = _write_png(ws_b.dir / "work" / "foreign.png")
            with self.assertRaisesRegex(ArtifactError, "outside allowed artifact roots"):
                register_artifact_file(foreign, ws=ws_a)
            self.assertEqual(_artifact_rows(ws_a), [])

    def test_symlink_escape_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            target = _write_png(Path(tmp) / "escape-target.png")
            link = ws.dir / "work" / "escape.png"
            try:
                os.symlink(target, link)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlink unavailable: {exc}")
            with self.assertRaisesRegex(ArtifactError, "symlink escape"):
                register_artifact_file(link, ws=ws)
            self.assertEqual(_artifact_rows(ws), [])

    def test_index_writes_are_atomic_and_thread_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            errors: list[BaseException] = []

            def add_one(n: int) -> None:
                try:
                    register_artifact_bytes(
                        PNG_BYTES + bytes([n]),
                        ws=ws,
                        name=f"shot-{n}.png",
                        mime="image/png",
                    )
                except BaseException as exc:  # noqa: BLE001 - test collects thread failure
                    errors.append(exc)

            threads = [threading.Thread(target=add_one, args=(n,)) for n in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            rows = _artifact_rows(ws)
            self.assertEqual(len(rows), 8)
            index = json.loads(artifact_index_path(ws).read_text(encoding="utf-8"))
            self.assertEqual(index["version"], 1)
            self.assertEqual(len(index["artifacts"]), 8)
            leftovers = [p for p in (ws.dir / "artifacts").iterdir() if p.name.startswith(".index.json")]
            self.assertEqual(leftovers, [])


class TestCliArtifactEnvelope(unittest.TestCase):
    def test_valid_cli_envelope_registered_and_rewritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            source = _write_png(ws.dir / "work" / "shot.png")
            payload = {
                "path": str(source),
                "name": "shot.png",
                "mime": "image/png",
                "kind": "image",
                "size": len(PNG_BYTES),
                "sha256": "claimed-not-trusted",
            }
            text = "before\n" + ARTIFACT_MARKER + json.dumps(payload) + "\nafter\n"
            cleaned, refs = extract_cli_artifacts(
                text,
                ws=ws,
                module="demo",
                tool="shot",
                session="ses_cli",
                run="run_cli",
            )
            self.assertEqual(len(refs), 1)
            ref = refs[0]
            self.assertIn(f"[artifact: {ref['id']} shot.png (image/png, {len(PNG_BYTES)} bytes)]", cleaned)
            self.assertNotIn(ARTIFACT_MARKER, cleaned)
            self.assertNotEqual(ref["sha256"], "claimed-not-trusted")
            self.assertEqual(ref["sha256"], hashlib.sha256(PNG_BYTES).hexdigest())
            self.assertIn("before\n", cleaned)
            self.assertTrue(cleaned.endswith("after\n"))

    def test_hostile_cli_claims_rejected_and_never_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            outside = _write_png(Path(tmp) / "outside.png")
            hostile_lines = [
                ARTIFACT_MARKER + "not-json",
                ARTIFACT_MARKER + json.dumps({"name": "missing.png"}),
                ARTIFACT_MARKER + json.dumps({"path": str(outside), "name": "outside.png"}),
            ]
            cleaned, refs = extract_cli_artifacts(
                "\n".join(hostile_lines),
                ws=ws,
                module="demo",
                tool="shot",
                session="ses_cli",
                run="run_cli",
            )
            self.assertEqual(refs, [])
            self.assertEqual(cleaned.count("[artifact rejected:"), 3)
            self.assertIn("missing path", cleaned)
            self.assertIn("outside allowed artifact roots", cleaned)
            self.assertEqual(_artifact_rows(ws), [])

    def test_executor_extracts_cli_stdout_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, env = _host_ws(tmp)
            source = _write_png(ws.dir / "work" / "shot.png")
            script = ws.dir / "work" / "emit_artifact.py"
            payload = {"path": str(source), "name": "shot.png", "mime": "image/png"}
            script.write_text(
                "import json\nprint('prefix')\nprint(" + repr(ARTIFACT_MARKER) + " + json.dumps(" + repr(payload) + "))\n",
                encoding="utf-8",
            )
            manifest = {
                "name": "artifactprobe",
                "verb": "python emit_artifact.py",
                "rests_on": "test",
                "cadence": "one_shot",
                "expected_exit": 0,
                "timeout_sec": 20,
                "cwd": str(ws.dir / "work"),
            }
            run_env = {
                **env,
                "AGENTS_SESSION_ID": "ses_exec",
                "AGENTS_RUN_ID": "run_exec",
                "HOME": os.environ.get("HOME", ""),
                "USERPROFILE": os.environ.get("USERPROFILE", ""),
                "PATH": os.environ.get("PATH", ""),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "COMSPEC": os.environ.get("COMSPEC", ""),
            }
            with patch.dict(os.environ, run_env, clear=True):
                rec = execute_job(manifest, log_path=None)
            self.assertEqual(rec["status"], "SUCCESS")
            self.assertIn("[artifact: art_", rec["stdout"])
            self.assertNotIn(ARTIFACT_MARKER, rec["stdout"])
            self.assertEqual(len(rec.get("artifacts") or []), 1)
            ref = rec["artifacts"][0]
            self.assertEqual(ref["session"], "ses_exec")
            self.assertEqual(ref["run"], "run_exec")
            self.assertTrue((ws.dir / ref["rel_path"]).is_file())


class TestMcpArtifactContent(unittest.TestCase):
    def test_mcp_image_block_registered_and_base64_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            blob = base64.b64encode(PNG_BYTES).decode("ascii")
            result = {
                "content": [
                    {"type": "text", "text": "captured"},
                    {"type": "image", "data": blob, "mimeType": "image/png"},
                ]
            }
            with artifact_context(ws=ws, module="mcp.browser", tool="screenshot", session="ses_mcp", run="run_mcp"):
                text = _content_text(result, default_module="mcp.browser", default_tool="screenshot")
            self.assertIsInstance(text, ArtifactToolResult)
            self.assertIn("captured", text)
            self.assertIn("[artifact: art_", text)
            self.assertNotIn(blob, text)
            refs = getattr(text, "artifacts")
            self.assertEqual(len(refs), 1)
            self.assertEqual(refs[0]["kind"], "image")
            self.assertEqual(refs[0]["mime"], "image/png")
            self.assertEqual(refs[0]["module"], "mcp.browser")
            self.assertEqual(refs[0]["tool"], "screenshot")
            self.assertEqual(refs[0]["session"], "ses_mcp")
            self.assertEqual(refs[0]["run"], "run_mcp")
            self.assertEqual((ws.dir / refs[0]["rel_path"]).read_bytes(), PNG_BYTES)

    def test_mcp_embedded_resource_blob_and_text_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            blob = base64.b64encode(PNG_BYTES).decode("ascii")
            result = {
                "content": [
                    {
                        "type": "resource",
                        "resource": {
                            "uri": "file:///tmp/capture.png",
                            "mimeType": "image/png",
                            "blob": blob,
                        },
                    },
                    {
                        "type": "embedded_resource",
                        "resource": {
                            "uri": "memory://notes/plain.txt",
                            "mimeType": "text/plain",
                            "text": "hello artifact",
                        },
                    },
                ]
            }
            with artifact_context(ws=ws, module="mcp.demo", tool="read", session="ses_res", run="run_res"):
                text = _content_text(result, default_module="mcp.demo", default_tool="read")
            refs = getattr(text, "artifacts", [])
            self.assertEqual(len(refs), 2)
            self.assertEqual(refs[0]["name"], "capture.png")
            self.assertEqual(refs[0]["kind"], "image")
            self.assertEqual(refs[1]["name"], "plain.txt")
            self.assertEqual((ws.dir / refs[1]["rel_path"]).read_text(encoding="utf-8"), "hello artifact")

    def test_invalid_mcp_image_base64_rejected_not_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            _host, ws, _env = _host_ws(tmp)
            result = {"content": [{"type": "image", "data": "!!!not-base64!!!", "mimeType": "image/png"}]}
            with artifact_context(ws=ws, module="mcp.browser", tool="screenshot"):
                text = _content_text(result)
            self.assertIn("[artifact rejected: invalid base64 artifact data]", text)
            self.assertEqual(getattr(text, "artifacts", []), [])
            self.assertEqual(_artifact_rows(ws), [])


if __name__ == "__main__":
    unittest.main()
