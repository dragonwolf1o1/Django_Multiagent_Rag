"""Deterministic, dependency-light fake embedders. FOR TESTS / CI ONLY.

They let the whole pipeline (parsing -> chunking -> Qdrant -> retrieval -> API) run in
environments where model weights are unavailable. They are lexical hashes, not semantic models.
"""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Sequence

from PIL import Image

from rag_core.embeddings.sparse import tokenize


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [1.0 / math.sqrt(len(vec))] * len(vec)
    return [v / norm for v in vec]


class HashTextEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        return _normalise(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class HashImageEmbedder:
    """8x8 grayscale thumbnail (mean-centred). Image->image similarity works; text->image does not."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def embed_images(self, images: Sequence[bytes]) -> list[list[float]]:
        out = []
        for raw in images:
            with Image.open(io.BytesIO(raw)) as im:
                px = list(im.convert("L").resize((8, 8)).tobytes())
            mean = sum(px) / len(px)
            out.append(_normalise([p - mean for p in px][: self.dim]))
        return out

    def embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            vec[int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "big") % self.dim] += 1.0
        return _normalise(vec)
