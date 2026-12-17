"""Qdrant adapter: hybrid (dense + BM25-style sparse, RRF-fused) text search and image search.

Multi-tenancy: every point carries `owner_id`; every read and delete is filtered by it, so one
user can never see another user's vectors. `owner_id` is indexed as a Qdrant tenant key.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag_core.config import Settings
from rag_core.exceptions import ConfigurationError, UpstreamUnavailable
from rag_core.types import Hit, ImagePoint, TextPoint

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "sparse"
_BATCH = 128
F = TypeVar("F", bound=Callable[..., Any])


def _wrap_errors(fn: F) -> F:
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ResponseHandlingException, UnexpectedResponse, ConnectionError, TimeoutError) as exc:
            log.warning("qdrant call %s failed: %s", fn.__name__, exc)
            raise UpstreamUnavailable("The vector database is unavailable.") from exc

    return inner  # type: ignore[return-value]


class QdrantStore:
    def __init__(self, settings: Settings, text_dim: int, image_dim: int):
        self.s = settings
        self.text_dim = text_dim
        self.image_dim = image_dim
        loc = settings.qdrant_location
        if loc == ":memory:":
            self.client = QdrantClient(":memory:")
        elif loc:
            self.client = QdrantClient(path=loc)
        else:
            key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
            self.client = QdrantClient(
                url=settings.qdrant_url, api_key=key, timeout=settings.qdrant_timeout_s
            )

    # ------------------------------------------------------------------ lifecycle
    @_wrap_errors
    def ensure_collections(self) -> None:
        self._ensure(self.s.text_collection, self.text_dim, sparse=True)
        self._ensure(self.s.image_collection, self.image_dim, sparse=False)

    def _ensure(self, name: str, dim: int, *, sparse: bool) -> None:
        if not self.client.collection_exists(name):
            try:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config={
                        DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)
                    },
                    sparse_vectors_config=(
                        {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)}
                        if sparse
                        else None
                    ),
                    on_disk_payload=True,  # payload carries chunk text; keep it off RAM
                )
            except UnexpectedResponse:
                if not self.client.collection_exists(name):  # lost a creation race => fine
                    raise
            self._quiet_indexes(name)
            return
        size = self.client.get_collection(name).config.params.vectors[DENSE].size
        if size != dim:
            raise ConfigurationError(
                f"Collection '{name}' has dimension {size} but the configured model produces "
                f"{dim}. Re-index into a new collection (change RAG_*_COLLECTION)."
            )

    def _create_indexes(self, name: str) -> None:
        try:
            self.client.create_payload_index(
                name,
                "owner_id",
                field_schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
            )
            self.client.create_payload_index(name, "doc_id", field_schema=models.PayloadSchemaType.KEYWORD)
        except Exception as exc:  # noqa: BLE001 - embedded mode ignores indexes
            log.debug("payload index creation skipped: %s", exc)

    def _quiet_indexes(self, name: str) -> None:
        import warnings

        with warnings.catch_warnings():  # embedded Qdrant warns that indexes are no-ops
            warnings.simplefilter("ignore", UserWarning)
            self._create_indexes(name)

    @_wrap_errors
    def ping(self) -> bool:
        self.client.get_collections()
        return True

    # --------------------------------------------------------------------- writes
    @_wrap_errors
    def upsert_text(self, points: Sequence[TextPoint]) -> None:
        for i in range(0, len(points), _BATCH):
            batch = points[i : i + _BATCH]
            self.client.upsert(
                self.s.text_collection,
                points=[
                    models.PointStruct(
                        id=p.id,
                        vector={
                            DENSE: p.dense,
                            SPARSE: models.SparseVector(
                                indices=p.sparse_indices, values=p.sparse_values
                            ),
                        },
                        payload=p.payload,
                    )
                    for p in batch
                ],
                wait=True,
            )

    @_wrap_errors
    def upsert_images(self, points: Sequence[ImagePoint]) -> None:
        for i in range(0, len(points), _BATCH):
            batch = points[i : i + _BATCH]
            self.client.upsert(
                self.s.image_collection,
                points=[
                    models.PointStruct(id=p.id, vector={DENSE: p.dense}, payload=p.payload)
                    for p in batch
                ],
                wait=True,
            )

    @_wrap_errors
    def delete_document(self, owner_id: str, doc_id: str) -> None:
        selector = models.FilterSelector(filter=self._filter(owner_id, [doc_id]))
        for collection in (self.s.text_collection, self.s.image_collection):
            self.client.delete(collection, points_selector=selector, wait=True)

    # ---------------------------------------------------------------------- reads
    @staticmethod
    def _filter(owner_id: str, doc_ids: Sequence[str] | None = None) -> models.Filter:
        must: list[models.Condition] = [
            models.FieldCondition(key="owner_id", match=models.MatchValue(value=str(owner_id)))
        ]
        if doc_ids:
            must.append(
                models.FieldCondition(key="doc_id", match=models.MatchAny(any=[str(d) for d in doc_ids]))
            )
        return models.Filter(must=must)

    @_wrap_errors
    def search_text(
        self,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        *,
        owner_id: str,
        limit: int,
        doc_ids: Sequence[str] | None = None,
    ) -> list[Hit]:
        flt = self._filter(owner_id, doc_ids)
        prefetch = [models.Prefetch(query=dense, using=DENSE, filter=flt, limit=limit * 2)]
        if sparse_indices:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(indices=sparse_indices, values=sparse_values),
                    using=SPARSE,
                    filter=flt,
                    limit=limit * 2,
                )
            )
        res = self.client.query_points(
            self.s.text_collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return [self._to_hit(p, "text") for p in res.points]

    @_wrap_errors
    def search_images(
        self,
        dense: list[float],
        *,
        owner_id: str,
        limit: int,
        doc_ids: Sequence[str] | None = None,
    ) -> list[Hit]:
        if limit <= 0:
            return []
        res = self.client.query_points(
            self.s.image_collection,
            query=dense,
            using=DENSE,
            query_filter=self._filter(owner_id, doc_ids),
            limit=limit,
            with_payload=True,
        )
        return [self._to_hit(p, "image") for p in res.points]

    @_wrap_errors
    def get_image(self, image_id: str, owner_id: str) -> Hit | None:
        found = self.client.retrieve(
            self.s.image_collection, ids=[image_id], with_payload=True, with_vectors=False
        )
        if not found or (found[0].payload or {}).get("owner_id") != str(owner_id):
            return None  # same answer for "missing" and "not yours": no enumeration
        return self._to_hit(found[0], "image")  # Records have no score; _to_hit defaults to 0.0

    @_wrap_errors
    def count_document(self, owner_id: str, doc_id: str) -> int:
        flt = self._filter(owner_id, [doc_id])
        return sum(
            self.client.count(c, count_filter=flt, exact=True).count
            for c in (self.s.text_collection, self.s.image_collection)
        )

    @staticmethod
    def _to_hit(p: Any, modality: str) -> Hit:
        pl = p.payload or {}
        return Hit(
            id=str(p.id),
            score=float(getattr(p, "score", 0.0) or 0.0),
            modality=modality,  # type: ignore[arg-type]
            doc_id=pl.get("doc_id", ""),
            filename=pl.get("filename", ""),
            page=pl.get("page"),
            text=pl.get("text"),
            kind=pl.get("kind", "text" if modality == "text" else "image"),
            section=pl.get("section"),
            image_id=pl.get("image_id") or (str(p.id) if modality == "image" else None),
            asset_key=pl.get("asset_key"),
            mime=pl.get("mime"),
            caption=pl.get("caption"),
        )
