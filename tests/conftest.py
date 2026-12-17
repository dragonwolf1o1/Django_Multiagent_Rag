from __future__ import annotations

import pytest

from rag_core.assets import AssetStore
from rag_core.config import Settings
from rag_core.embeddings.hashing import HashImageEmbedder, HashTextEmbedder
from rag_core.embeddings.local_models import NoopReranker
from rag_core.service import RAGService
from rag_core.vectorstore.qdrant_store import QdrantStore
from tests.helpers import StubLLM


@pytest.fixture
def core_settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        embedding_backend="hash",
        reranker_backend="none",
        qdrant_location=":memory:",
        asset_dir=tmp_path / "assets",
        image_min_score=-1.0,
        min_image_side=16,
        caption_images=True,
    )


@pytest.fixture
def llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
def service(core_settings, llm) -> RAGService:
    text = HashTextEmbedder(core_settings.hash_text_dim)
    image = HashImageEmbedder(core_settings.hash_image_dim)
    store = QdrantStore(core_settings, text.dim, image.dim)
    store.ensure_collections()
    return RAGService(
        core_settings,
        text_embedder=text,
        image_embedder=image,
        reranker=NoopReranker(),
        store=store,
        llm=llm,
        assets=AssetStore(core_settings.asset_dir),
    )
