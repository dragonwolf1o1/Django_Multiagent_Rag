"""Interfaces. Swap any implementation (e.g. a vLLM / ONNX / OpenVINO backend) behind these."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rag_core.types import Hit


class TextEmbedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ImageEmbedder(Protocol):
    """Joint image/text space (CLIP / SigLIP family) so text queries can retrieve images."""

    dim: int

    def embed_images(self, images: Sequence[bytes]) -> list[list[float]]: ...

    def embed_text(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]: ...
