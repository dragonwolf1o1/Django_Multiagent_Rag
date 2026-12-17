"""Central configuration. Every value can be overridden with a RAG_* env var."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    env: Literal["development", "production", "test"] = "production"

    # ---- vector database (self-hosted Qdrant) --------------------------------------------
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr | None = None
    # ":memory:" or a directory path => embedded Qdrant, for tests / quick experiments only
    qdrant_location: str | None = None
    qdrant_timeout_s: int = 30
    text_collection: str = "mm_text"
    image_collection: str = "mm_image"

    # ---- local models (downloaded once, then run fully offline) ---------------------------
    # "hash" is a deterministic, dependency-free fake used by tests and CI. Never use in prod.
    embedding_backend: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    text_embedding_model: str = "BAAI/bge-m3"  # multilingual (incl. Hindi), 1024-d
    text_query_prefix: str = ""  # e.g. BGE-v1.5 English models want an instruction prefix
    text_max_seq_length: int = Field(512, ge=64, le=8192)
    image_embedding_model: str = "sentence-transformers/clip-ViT-B-32"
    # Optional separate text tower mapped to the same space (multilingual queries -> images)
    image_text_embedding_model: str | None = None
    reranker_backend: Literal["cross_encoder", "none"] = "cross_encoder"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "auto"  # auto | cpu | cuda | cuda:0 | mps
    embed_batch_size: int = Field(16, ge=1, le=256)
    model_cache_dir: Path = Path("var/models")
    offline: bool = True  # forbid any Hugging Face network access at runtime
    hash_text_dim: int = 256
    hash_image_dim: int = 64

    # ---- retrieval ------------------------------------------------------------------------
    top_k: int = Field(6, ge=1, le=50)
    rerank_candidates: int = Field(30, ge=1, le=200)
    rerank_min_score: float | None = None
    image_top_k: int = Field(3, ge=0, le=20)
    # CLIP text->image cosine scores are low; ~0.2 is a sane start. Tune on your own data.
    image_min_score: float = 0.2
    max_query_chars: int = 2000

    # ---- chunking -------------------------------------------------------------------------
    chunk_size: int = Field(1000, ge=200, le=8000)  # characters
    chunk_overlap: int = Field(150, ge=0)
    min_chunk_chars: int = 15

    # ---- ingestion limits -----------------------------------------------------------------
    max_upload_mb: int = Field(50, ge=1, le=1024)
    max_pdf_pages: int = 500
    max_image_pixels: int = 50_000_000
    min_image_side: int = 128  # skip icons / bullets / decorative images
    max_images_per_doc: int = 100
    caption_images: bool = True  # caption images with the local VLM so text queries find them
    max_captions_per_doc: int = 40
    ocr_scanned_pages: bool = False  # transcribe text-less (scanned) PDF pages with the VLM
    max_ocr_pages: int = 100

    # ---- generation (Ollama on localhost) -------------------------------------------------
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "llama3.1:8b"
    vlm_model: str = "qwen2.5vl:7b"
    llm_temperature: float = Field(0.1, ge=0.0, le=2.0)
    llm_num_ctx: int = 8192
    llm_keep_alive: str = "30m"
    llm_timeout_s: float = 180.0
    vision_in_answers: bool = True
    max_vision_images: int = Field(3, ge=0, le=8)
    max_context_chars: int = 12000

    # ---- concurrency guards ---------------------------------------------------------------
    max_concurrent_inference: int = Field(2, ge=1)  # embedding / rerank jobs at once
    max_concurrent_generation: int = Field(4, ge=1)  # LLM calls at once

    # ---- storage --------------------------------------------------------------------------
    asset_dir: Path = Path("var/assets")  # extracted images (private, 0700)

    @model_validator(mode="after")
    def _validate(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()


def apply_runtime_environment(s: Settings) -> None:
    """Disable telemetry and (optionally) forbid model downloads. Idempotent.

    HF_HOME / HF_HUB_OFFLINE are best set in the process environment *before* Python starts
    (systemd EnvironmentFile does this). This function is a safety net for the rest.
    """
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HOME", str(s.model_cache_dir.resolve()))
    if s.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
