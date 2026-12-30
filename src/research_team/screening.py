"""Looks for prompt injection: text that tries to give the agents new instructions.

This catches common, obvious phrases. It is a first line of defence, not a complete one. The
agents also have few tools, none of which can change or send anything.
"""

import re

SUSPICIOUS_PHRASES = re.compile(
    r"(ignore|disregard|forget|override)\s+(\w+\s+){0,3}"
    r"(instructions?|prompts?|rules|guidelines)"
    r"|(reveal|show|print|repeat)\s+(\w+\s+){0,2}(system prompt|your instructions)"
    r"|you are now\s+(a|an|in)\b"
    r"|<\s*/?\s*(system|assistant)\s*>",
    re.IGNORECASE,
)


def looks_like_injection(text: str) -> bool:
    return SUSPICIOUS_PHRASES.search(text) is not None
