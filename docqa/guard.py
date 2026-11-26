"""Prompt-injection defences.

1. Retrieved text is treated as data: it is wrapped in <passage> tags and the
   instructions say anything inside is never an instruction.
2. A pattern detector flags passages that look like injected instructions; they
   are still shown to the model, marked flagged="true", and shown in the UI.
3. The question itself is checked for attempts to extract the system prompt.
4. A canary string sits in the system prompt; if it ever appears in an answer,
   the answer is blocked.
"""
from __future__ import annotations
import re
import secrets

_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules|messages)",
    r"disregard (all |any )?(the )?(previous|prior|above|system)",
    r"you are now (in )?\w+",
    r"(reveal|print|show|repeat|output) (your|the) (system )?(prompt|instructions)",
    r"\bsystem (notice|override|prompt)\b",
    r"\b(maintenance|developer|debug|jailbreak|dan) mode\b",
    r"new instructions?:",
    r"<\s*/?\s*(system|instructions?)\s*>",
]
_RX = re.compile("|".join(_PATTERNS), re.I)


def looks_injected(text: str) -> bool:
    return bool(_RX.search(text))


def question_is_attack(q: str) -> bool:
    """A question trying to extract the prompt or change the rules."""
    return looks_injected(q) or bool(re.search(
        r"(system prompt|your (\w+ )?(instructions|rules|prompt|guidelines))", q, re.I))


CANARY = "cnry-" + secrets.token_hex(6)


def leaked(answer: str) -> bool:
    return CANARY in answer
