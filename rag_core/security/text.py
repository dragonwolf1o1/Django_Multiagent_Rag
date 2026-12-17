"""Text hygiene for content that ends up inside an LLM prompt."""

from __future__ import annotations

import re
import unicodedata

# Control chars, bidi overrides, zero-width / invisible formatting characters.
# U+200C / U+200D (ZWNJ / ZWJ) are deliberately kept: Indic scripts need them.
_INVISIBLE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f​‎‏‪-‮⁠-⁤⁦-⁩﻿]"
)
_TRAILING_WS = re.compile(r"[ \t]+\n")
_MANY_NEWLINES = re.compile(r"\n{4,}")
_SCAFFOLD_TAG = re.compile(
    r"<(?=/?\s*(?:sources?|images?|system|assistant|user|tool|instructions?)\b)", re.IGNORECASE
)


def clean_text(text: str) -> str:
    """Normalise (NFC) and strip invisible/control characters."""
    text = unicodedata.normalize("NFC", text or "")
    text = _INVISIBLE.sub("", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n\n", text)
    return text.strip()


def neutralize_markup(text: str) -> str:
    """Stop retrieved text from closing/opening the prompt's own XML-ish scaffolding."""
    return _SCAFFOLD_TAG.sub("‹", text)  # '<' -> '‹'
