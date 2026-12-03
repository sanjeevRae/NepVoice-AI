"""Filler policy engine for NepVoice (docs/human-voice-requirements.md).

The LLM only SUGGESTS a filler hint. This engine has final authority:
it decides whether a filler may be spoken, which one, and in what form
(TTS text vs recorded clip vs silence). Protected spans (prices, numbers,
names, dates, confirmations) come from structured business entities,
never from regex over free text alone.
"""
from __future__ import annotations
import re
import time
from dataclasses import dataclass, field

# Filler inventory: (surface forms per language, clip id or None)
FILLERS = {
    "ack":        {"ne": ["अँ", "ल"],        "en": ["hmm"],        "clip": "ack"},
    "think":      {"ne": ["हम्म", "अँ"],      "en": ["hmm", "umm"], "clip": "think"},
    "transition": {"ne": ["ल", "ए"],          "en": ["hmm"],        "clip": "transition"},
    "wait":       {"ne": ["अँ"],              "en": ["hmm"],        "clip": "wait"},
}

@dataclass
class PolicyState:
    last_filler_at: float = 0.0        # monotonic seconds
    turns_since_filler: int = 99
    fillers_this_minute: list = field(default_factory=list)  # timestamps
    last_filler_kind: str | None = None

@dataclass
class Decision:
    allowed: bool
    form: str | None = None            # "tts" | "clip" | None
    text: str | None = None            # filler surface text when form == "tts"
    clip: str | None = None            # clip id when form == "clip"
    reason: str = ""

# Hard rules (ChatGPT 9.0 + Gemini 7.5 reviews, adopted 2026-12-02)
MAX_PER_MINUTE = 5
TARGET_PER_MINUTE = 4
COOLDOWN_S = 12.0
MIN_TURNS_BETWEEN = 2
SHORT_TURN_WORDS = 8                   # no filler in turns shorter than this (except ack)
WAIT_TRIGGER_MS = 600                  # waiting sound only after this much tool delay

_PROTECTED_RE = re.compile(
    r"(रु\.?\s*[\d,]+|rs\.?\s*[\d,]+|\b\d[\d,]*\b|९[०-९,]*|[०-९][०-९,]*)",
    re.IGNORECASE,
)

def has_protected_span(text: str, entities: list[str] | None = None) -> bool:
    """True when the reply text carries protected information.
    Structured entities from business logic are authoritative; the regex
    is only a safety net for stray digits/prices."""
    if entities:
        for e in entities:
            if e and e in text:
                return True
    return bool(_PROTECTED_RE.search(text))

class FillerPolicy:
    def __init__(self, tts_tested: set[str] | None = None, clips_available: set[str] | None = None):
        # Fillers whose TTS pronunciation passed the F01-F10 probe set.
        self.tts_tested = tts_tested or set()
        # Recorded clips that exist in the library (by clip id).
        self.clips_available = clips_available or set()
        self.state = PolicyState()

    def decide(self, *, kind: str, reply_text: str, lang: str,
               entities: list[str] | None = None, is_confirmation: bool = False,
               is_greeting_or_closing: bool = False, tool_wait_ms: int = 0,
               now: float | None = None) -> Decision:
        now = time.monotonic() if now is None else now
        st = self.state
        words = len(reply_text.split())

        if kind == "wait":
            if tool_wait_ms < WAIT_TRIGGER_MS:
                return Decision(False, reason="wait below trigger threshold")
        else:
            if is_confirmation:
                return Decision(False, reason="confirmation/readback: never")
            if is_greeting_or_closing:
                return Decision(False, reason="greeting/closing: never")
            if has_protected_span(reply_text, entities):
                return Decision(False, reason="protected span in reply")
            if words < SHORT_TURN_WORDS and kind != "ack":
                return Decision(False, reason="short turn")
            if now - st.last_filler_at < COOLDOWN_S:
                return Decision(False, reason="cooldown")
            if st.turns_since_filler < MIN_TURNS_BETWEEN:
                return Decision(False, reason="too soon after previous filler turn")
            if kind == st.last_filler_kind:
                return Decision(False, reason="same kind twice in a row")

        st.fillers_this_minute = [t for t in st.fillers_this_minute if now - t < 60]
        if len(st.fillers_this_minute) >= MAX_PER_MINUTE:
            return Decision(False, reason="per-minute ceiling")

        spec = FILLERS.get(kind)
        if spec is None:
            return Decision(False, reason="unknown kind")
        surface = spec["ne" if lang == "ne" else "en"][0]
        # Fallback hierarchy: tested TTS -> recorded clip -> silence.
        if surface in self.tts_tested:
            form, text, clip = "tts", surface, None
        elif spec["clip"] in self.clips_available:
            form, text, clip = "clip", None, spec["clip"]
        else:
            return Decision(False, reason="no tested rendering available; silence wins")

        st.last_filler_at = now
        st.turns_since_filler = 0
        st.last_filler_kind = kind
        st.fillers_this_minute.append(now)
        return Decision(True, form=form, text=text, clip=clip, reason="ok")

    def note_turn_without_filler(self):
        self.state.turns_since_filler += 1
