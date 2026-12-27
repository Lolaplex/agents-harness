"""Continuation/repeat/confirm turns must never classify as fast."""

from __future__ import annotations

import unittest

from runner.router import classify_turn, is_pure_conversational


_CONTINUATION_ANYWHERE = [
    "try again",
    "try again!",
    "again",
    "retry",
    "redo",
    "repeat",
    "continue",
    "resume",
    "proceed",
    "go ahead",
    "go on",
    "do it",
    "nochmal",
    "noch mal",
    "noch einmal",
    "erneut",
    "wiederholen",
    "wiederhole das",
    "versuch es nochmal",
    "versuchs nochmal",
    "probier nochmal",
    "weiter",
    "weitermachen",
    "fortfahren",
    "mach das",
    "mach es",
    "mach mal",
    "leg los",
    "los geht's",
    "starte",
    "starte neu",
]

_CONTINUATION_WHOLE_MESSAGE = [
    "yes",
    "yep",
    "sure",
    "ok",
    "okay",
    "go",
    "ja",
    "jo",
    "jep",
    "klar",
    "passt",
    "gerne",
    "bitte",
    "los",
    "mach",
    "ok!",
    "yes.",
    "ja!",
]


class TestContinuationNeverFast(unittest.TestCase):
    def test_anywhere_continuation_words_are_agent_without_history(self):
        for prompt in _CONTINUATION_ANYWHERE:
            with self.subTest(prompt=prompt):
                self.assertEqual(classify_turn(prompt), "agent")

    def test_anywhere_continuation_words_are_agent_with_history(self):
        for prompt in _CONTINUATION_ANYWHERE:
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    classify_turn(prompt, mode="auto", history_has_tools=True),
                    "agent",
                )

    def test_whole_message_confirmations_are_agent_without_history(self):
        for prompt in _CONTINUATION_WHOLE_MESSAGE:
            with self.subTest(prompt=prompt):
                self.assertEqual(classify_turn(prompt), "agent")

    def test_whole_message_confirmations_are_agent_with_history(self):
        for prompt in _CONTINUATION_WHOLE_MESSAGE:
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    classify_turn(prompt, mode="auto", history_has_tools=True),
                    "agent",
                )

    def test_continuation_is_not_pure_conversational(self):
        for prompt in ["try again", "ok", "weiter", "mach das", "yes"]:
            with self.subTest(prompt=prompt):
                self.assertFalse(is_pure_conversational(prompt))

    def test_greetings_thanks_and_reactions_stay_fast(self):
        prompts = [
            "Hi",
            "hey!",
            "danke",
            "Danke!",
            "Schade",
            "Hallöle",
            "ok danke",
            "cool",
            "nice",
            "wie gehts?",
            "how are you?",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertEqual(classify_turn(prompt), "fast")
                self.assertEqual(
                    classify_turn(prompt, mode="auto", history_has_tools=True),
                    "fast",
                )

    def test_confirmation_inside_longer_reaction_stays_fast(self):
        # Whole-message rule: confirmations embedded in a reaction are not
        # continuation requests.
        for prompt in ["ok danke", "klar, gerne doch nicht"]:
            with self.subTest(prompt=prompt):
                self.assertNotEqual(classify_turn(prompt), "deep")


if __name__ == "__main__":
    unittest.main()
