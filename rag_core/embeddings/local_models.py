"""Real local backends built on sentence-transformers. All imports are lazy.

Privacy notes
  * Models load from `model_cache_dir` with local_files_only when RAG_OFFLINE=true, so a
    missing weight fails loudly instead of silently reaching out to the internet.
  * trust_remote_code is always False: no arbitrary code is pulled in with a model.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Sequence

from rag_core.config import Settings
from rag_core.types import Hit


def resolve_device(preference: str) -> str:
    if preference != "auto":
        return preference
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _load_st(name: str, s: Settings, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        name,
        device=device,
        cache_folder=str(s.model_cache_dir),
        local_files_only=s.offline,
        trust_remote_code=False,
    )


class SentenceTransformerTextEmbedder:
    def __init__(self, s: Settings):
        self._model = _load_st(s.text_embedding_model, s, resolve_device(s.device))
        self._model.max_seq_length = s.text_max_seq_length
        self._batch = s.embed_batch_size
        self._prefix = s.text_query_prefix
        self._lock = threading.Lock()
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        with self._lock:
            vecs = self._model.encode(
                list(texts),
                batch_size=self._batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vecs.tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self._prefix + text])[0]


class SentenceTransformerImageEmbedder:
    """CLIP-family model: one tower for images, one (possibly multilingual) for text."""

    def __init__(self, s: Settings):
        device = resolve_device(s.device)
        self._img = _load_st(s.image_embedding_model, s, device)
        other = s.image_text_embedding_model
        self._txt = self._img if not other or other == s.image_embedding_model else _load_st(other, s, device)
        self._batch = s.embed_batch_size
        self._lock = threading.Lock()
        self.dim = int(self._img.get_sentence_embedding_dimension())

    def embed_images(self, images: Sequence[bytes]) -> list[list[float]]:
        from PIL import Image

        pil = []
        for raw in images:
            with Image.open(io.BytesIO(raw)) as im:
                pil.append(im.convert("RGB").copy())
        with self._lock:
            vecs = self._img.encode(
                pil,
                batch_size=self._batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vecs.tolist()

    def embed_text(self, text: str) -> list[float]:
        # CLIP's text tower accepts at most 77 tokens and the wrapper does not truncate.
        text = text[:200]
        with self._lock:
            vec = self._txt.encode(
                [text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )[0]
        return vec.tolist()


class CrossEncoderReranker:
    def __init__(self, s: Settings):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            s.reranker_model,
            max_length=s.text_max_seq_length,
            device=resolve_device(s.device),
            local_files_only=s.offline,
            trust_remote_code=False,
        )
        self._batch = s.embed_batch_size
        self._min = s.rerank_min_score
        self._lock = threading.Lock()

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []
        pairs = [(query, h.text or "") for h in hits]
        with self._lock:
            scores = self._model.predict(pairs, batch_size=self._batch, show_progress_bar=False)
        for hit, score in zip(hits, scores, strict=True):
            hit.score = float(score)
        ranked = sorted(hits, key=lambda h: h.score, reverse=True)
        if self._min is not None:
            ranked = [h for h in ranked if h.score >= self._min]
        return ranked[:top_k]


class NoopReranker:
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        return hits[:top_k]
