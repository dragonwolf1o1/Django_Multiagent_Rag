"""Model-free lexical (BM25-style) sparse vectors for hybrid search.

Tokens are hashed into Qdrant sparse-vector indices. Documents store a saturated term
frequency; the collection's IDF modifier supplies the IDF at query time, so this behaves like
BM25 without any model download or extra service. Unicode-aware (Devanagari combining marks
are kept inside tokens).
"""

from __future__ import annotations

import unicodedata
import zlib
from collections import Counter

import regex

_TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with".split()
)
_K1, _B, _AVG_LEN = 1.2, 0.75, 180.0


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold())
    return [t for t in tokens if t not in _STOPWORDS and len(t) <= 40]


def _index(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def sparse_document(text: str) -> tuple[list[int], list[float]]:
    tokens = tokenize(text)
    counts = Counter(_index(t) for t in tokens)
    norm = _K1 * (1 - _B + _B * (len(tokens) or 1) / _AVG_LEN)
    indices = list(counts.keys())
    values = [c * (_K1 + 1) / (c + norm) for c in counts.values()]
    return indices, values


def sparse_query(text: str) -> tuple[list[int], list[float]]:
    indices = sorted({_index(t) for t in tokenize(text)})
    return indices, [1.0] * len(indices)
