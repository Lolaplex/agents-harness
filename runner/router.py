"""Deterministic turn-tier router.

The router is deliberately local and cheap: no model call, no embedding, no
state. It only decides how much tool context a turn needs. Uncertain input
falls back toward the safer, more capable tier.
"""

from __future__ import annotations

import re
from typing import Literal

TurnTier = Literal["fast", "agent", "deep"]

_FAST_MAX_CHARS = 140
_DEEP_LONG_CHARS = 500

_EXPLICIT_DEEP = re.compile(
    r"(?<!\w)(?:"
    r"refactor(?:ing|ed|s)?|architect(?:ing|ed|s|ure)?|"
    r"migrat(?:e|ed|ing|ion|ions)|audit(?:ing|ed|s)?|"
    r"implement(?:ing|ed|s|ation)?|multi[-\s]?step|plan(?:s|ned|ning)?|"
    r"refaktor(?:ieren|ierte|iert|ierung)?|architekt(?:ur|en|isch)?|"
    r"migration(?:en)?|implementier(?:e|en|t|ung)?|umsetz(?:en|ung|t)?|"
    r"mehrschritt(?:ig|e)?|plane(?:n|st|t)"
    r")(?!\w)",
    re.IGNORECASE,
)

_URL = re.compile(r"https?://", re.IGNORECASE)
_WINDOWS_PATH = re.compile(r"(?<!\w)[a-z]:[\\/]", re.IGNORECASE)
_POSIX_PATH = re.compile(r"(?<!\S)(?:\./|\.\./|~/|/[^\s]+)")
_PATHLIKE_TOKEN = re.compile(
    r"(?<!\w)(?:src|test|tests|runner|app|lib|bin|scripts?|docs?)/[^\s]*",
    re.IGNORECASE,
)
_FILE_EXTENSION = re.compile(
    r"(?<!\w)[\w.,@+-]*\.(?:py|ts|tsx|js|jsx|json|jsonl|md|markdown|yaml|yml|toml|rs|go|java|cs|cpp|c|h|sh|ps1|sql|html|css)(?!\w)",
    re.IGNORECASE,
)
_CODE_SHAPE = re.compile(
    r"(?<!\w)(?:def|class|function|const|let|var|import|export|interface|struct|enum)\s+\w+",
    re.IGNORECASE,
)

_ACTION_WORDS = re.compile(
    r"(?<!\w)(?:"
    r"read|write|edit|run|exec|execute|fix|debug|build|test|commit|push|git|"
    r"search|find|grep|list|open|browse|scrape|calendar|schedule|remember|memory|"
    r"save|delete|install|deploy|refactor|inspect|check|file|folder|repo|branch|"
    r"pr|issue|board|terminal"
    r")(?:s|ed)?(?!\w)|"
    r"(?<!\w)(?:lies|schreib|such|prüf|pruef|bau|merk|speicher|lösch|loesch)\w*|"
    r"(?<!\w)(?:datei|ordner|kalender)(?!\w)|"
    r"zeig\s+mir",
    re.IGNORECASE,
)

_QUESTION_STARTS = {
    "what", "why", "how", "when", "where", "who", "which", "whose", "whom",
    "is", "are", "was", "were", "can", "could", "would", "should", "do", "does", "did",
    "was", "warum", "wieso", "wie", "wann", "wo", "wer", "wen", "wem", "welche", "welcher", "welches",
    "ist", "sind", "kann", "kannst", "können", "könntest", "bist", "hast", "haben",
}

# Structural boundary instead of a brittle exact-phrase greeting whitelist:
# words that point back to prior session/workspace state or technical tasks
# keep ambiguous short turns on the safer `agent` tier, while any dialect,
# typo, or casual short greeting ("Hallöle", "Heyho", "Mahlzeit", "Na du")
# routes directly to `fast` without maintaining a word dictionary.
_PURE_CONVERSATIONAL_MAX_CHARS = 48
_PURE_CONVERSATIONAL_MAX_WORDS = 6

_SESSION_OR_TECH_WORDS = re.compile(
    r"(?<!\w)(?:"
    r"prior|previous|earlier|above|before|approach|continue|resume|retry|undo|"
    r"error|errors|exception|traceback|stacktrace|crash|bug|bugs|fail|failed|failure|"
    r"code|script|app|server|service|client|daemon|relay|harness|klanker|mcp|tool|tools|"
    r"build|compile|deploy|docker|vps|database|db|sql|schema|api|endpoint|route|http|"
    r"token|secret|auth|login|key|keys|sync|share|hub|spoke|device|devices|workspace|"
    r"config|settings|env|package|module|plugin|skill|skills|trace|traces|log|logs|"
    r"vorher|vorherig\w*|davor|oben|ansatz|weiter|fortsetzen|fehler|absturz|problem\w*|"
    r"datenbank|einstellung\w*|zugriff|synchron\w*|teilen|gerät\w*|geraet\w*"
    r")(?!\w)",
    re.IGNORECASE,
)


# Continuation / repeat / confirm-work requests are never pure conversational:
# they always refer back to prior work, so they need at least the `agent` tier
# even when they are short and contain no technical vocabulary.
_CONTINUATION = re.compile(
    r"(?<!\w)(?:"
    r"try\s+again|again|retry|redo|repeat|continue|resume|proceed|"
    r"go\s+ahead|go\s+on|do\s+it|"
    r"nochmal|noch\s+mal|noch\s+einmal|erneut|wiederhol\w*|versuch\w*|probier\w*|"
    r"weitermachen|weiter|fortfahren|mach\s+das|mach\s+es|mach\s+mal|"
    r"leg\s+los|los\s+geht.s|starte\w*"
    r")(?!\w)",
    re.IGNORECASE,
)

# Bare confirmations only count as continuation when they are the whole
# message (ignoring punctuation) — "ok danke" is a reaction, not a confirm.
_CONTINUATION_WHOLE = re.compile(
    r"^\W*(?:yes|yep|sure|ok|okay|go|ja|jo|jep|klar|passt|gerne|bitte|los|mach)\W*$",
    re.IGNORECASE,
)


def _is_continuation(text: str) -> bool:
    return bool(_CONTINUATION.search(text) or _CONTINUATION_WHOLE.match(text.strip()))


def _clean_words(text: str) -> str:
    """Lowercase word form for structural short-turn checks."""
    text = text.strip().lower().replace("'", "").replace("’", "").replace("`", "")
    text = re.sub(r"[^\w\s]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _normalized(prompt: str) -> str:
    return re.sub(r"\s+", " ", (prompt or "").strip().lower())


def _line_count(prompt: str) -> int:
    stripped = (prompt or "").strip()
    if not stripped:
        return 0
    return len(stripped.splitlines())


def _has_workspace_or_code_reference(prompt: str) -> bool:
    text = prompt or ""
    if not any(marker in text for marker in ("`", "@", "/", "\\", ".", ":")):
        return False
    return bool(
        "```" in text
        or _URL.search(text)
        or "@" in text
        or _WINDOWS_PATH.search(text)
        or _POSIX_PATH.search(text)
        or _PATHLIKE_TOKEN.search(text)
        or _FILE_EXTENSION.search(text)
    )


def _has_action_intent(text: str) -> bool:
    return bool(_ACTION_WORDS.search(text))


def _has_session_or_tech_reference(text: str) -> bool:
    return bool(_SESSION_OR_TECH_WORDS.search(text))


_SMALLTALK_QUESTION = re.compile(
    r"^(?:how\s+are\s+you|how\s+s\s+it\s+going|how\s+is\s+it\s+going|"
    r"what\s+s\s+up|what\s+is\s+up|who\s+are\s+you|what\s+are\s+you|"
    r"wie\s+geht\w*|was\s+geht\w*|alles\s+(?:klar|gut|fit|ok|okay)|"
    r"wer\s+bist\s+du|was\s+bist\s+du|bist\s+du\s+da|na\s+wie\b)",
    re.IGNORECASE,
)


def is_pure_conversational(prompt: str) -> bool:
    """Whether the prompt is a short self-contained conversational utterance
    (greetings, dialects, reactions, thanks, quick smalltalk) with zero tool,
    code, deep-work, or prior-session intent.

    Uses structural exclusion rather than a brittle exact-phrase dictionary so
    morphological variants and dialects ("Hallöle", "Heyho", "Servusle",
    "Dankeschön!") route to ``fast`` automatically.
    """
    text = _normalized(prompt)
    if not text or len(text) > _PURE_CONVERSATIONAL_MAX_CHARS or _line_count(prompt) > 1:
        return False
    if _has_workspace_or_code_reference(prompt) or _has_action_intent(text):
        return False
    if _EXPLICIT_DEEP.search(text) or _has_session_or_tech_reference(text):
        return False
    if _is_continuation(text):
        return False
    clean = _clean_words(text)
    words = clean.split() if clean else []
    if not words or len(words) > _PURE_CONVERSATIONAL_MAX_WORDS:
        return False
    stripped = (prompt or "").strip()
    is_question = stripped.endswith("?") or words[0] in _QUESTION_STARTS or bool(_CONCEPTUAL_START.search(clean))
    if is_question:
        # Knowledge questions ("what is recursion?") after tool history stay
        # eligible for agent context; personal smalltalk questions ("wie geht's?",
        # "how are you?", "wer bist du?") stay pure conversational.
        return bool(_SMALLTALK_QUESTION.search(clean))
    return True


_CONCEPTUAL_START = re.compile(
    r"^(?:explain|define|describe|meaning of|was ist|was bedeutet|erklaere|erkläre|definiere)\b",
    re.IGNORECASE,
)


def _short_self_contained_question(prompt: str, text: str) -> bool:
    stripped = (prompt or "").strip()
    if not stripped:
        return False
    clean = _clean_words(text)
    first = clean.split(" ", 1)[0] if clean else ""
    looks_like_question = (
        stripped.endswith("?")
        or first in _QUESTION_STARTS
        or bool(_CONCEPTUAL_START.search(clean))
    )
    return looks_like_question and not _has_action_intent(text)


def _fast_candidate(prompt: str) -> bool:
    text = _normalized(prompt)
    if not text or len(text) > _FAST_MAX_CHARS or _line_count(prompt) > 2:
        return False
    if _has_workspace_or_code_reference(prompt) or _has_action_intent(text):
        return False
    if _EXPLICIT_DEEP.search(text):
        return False
    if _is_continuation(text):
        return False
    return is_pure_conversational(prompt) or _short_self_contained_question(prompt, text)


def _deep_candidate(prompt: str) -> bool:
    text = prompt or ""
    lowered = text.lower()
    deep_markers = (
        "refactor", "architect", "migrat", "audit", "implement", "multi-step",
        "multi step", "plan", "refaktor", "architekt", "migration", "implementier",
        "umsetz", "mehrschritt",
    )
    if any(marker in lowered for marker in deep_markers) and _EXPLICIT_DEEP.search(text):
        return True
    if len(text.strip()) <= _DEEP_LONG_CHARS:
        return False
    code_keywords = (
        "def ", "class ", "function ", "const ", "let ", "var ", "import ",
        "export ", "interface ", "struct ", "enum ",
    )
    has_code_shape = any(keyword in lowered for keyword in code_keywords) and bool(
        _CODE_SHAPE.search(text)
    )
    if _has_workspace_or_code_reference(text) or has_code_shape:
        return True
    file_words = ("code", "coding", "file", "files", "folder", "repo", "repository", "architecture", "database", "schema", "api")
    if not any(word in lowered for word in file_words):
        return False
    return bool(
        re.search(
            r"(?<!\w)(?:code|coding|file|files|folder|repo|repository|architecture|database|schema|api)(?!\w)",
            text,
            re.IGNORECASE,
        )
    )


def classify_turn(
    prompt: str,
    *,
    mode: str = "auto",
    has_attachments: bool = False,
    history_has_tools: bool = False,
) -> TurnTier:
    """Classify one user turn into ``fast``, ``agent``, or ``deep``.

    ``fast`` is intentionally conservative. It is chosen for a short,
    self-contained conversational turn with no attachment, no path/code/URL
    reference, and no action-intent vocabulary. Recent tool context blocks
    ambiguous fast candidates, but exact smalltalk stays fast because it needs
    no tool reconstruction. Everything uncertain falls through to ``agent``;
    explicit multi-step or architecture-shaped work becomes ``deep``.
    """
    token = (mode or "auto").strip().lower()
    if token in ("fast", "agent", "deep"):
        return token  # type: ignore[return-value]
    if token != "auto":
        return "agent"
    if not has_attachments:
        if is_pure_conversational(prompt):
            return "fast"
        if not history_has_tools and _fast_candidate(prompt):
            return "fast"
    if _deep_candidate(prompt):
        return "deep"
    return "agent"
