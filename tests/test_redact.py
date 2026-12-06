"""Secret redaction parity tests."""

from __future__ import annotations

import unittest

from runner.redact import redact_tool_output


class TestSkTokenRedaction(unittest.TestCase):
    def test_canonical_sk_tokens_redacted(self):
        tokens = (
            "sk-1234567890",
            "sk-1234567890123456",
            "sk-1234567890abcdef1234567890",
            "sk-abcdefghijklmnopqrstuvwxyz",
            "sk-ant-api03-abcdefghijklmnopqrstuvwxyz",
            "sk-proj-ab12cd34ef56gh78zz90",
            "sk-or-v1-0123456789abcdef0123456789abcdef",
            "sk-live-1234567890abcdef",
            "sk-stderrsecret12345678",
        )
        for token in tokens:
            with self.subTest(token=token):
                self.assertEqual(
                    redact_tool_output(f"before {token} after"),
                    "before [redacted] after",
                )

    def test_nonsecret_sk_stems_preserved(self):
        texts = (
            "sk-short",
            "sk-implementation",
            "sk-implementation-details",
            "SK-IMPLEMENTATION-DETAILS",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(redact_tool_output(text), text)


if __name__ == "__main__":
    unittest.main()
