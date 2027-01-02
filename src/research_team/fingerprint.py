"""Gives a text a short code. Changing even one word of the text changes its code.

Each run saves the codes of everything its agents were told, so a change is always noticed, even
if nobody raised a version number.
"""

import hashlib


def make_fingerprint(*texts: str) -> str:
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:8]
