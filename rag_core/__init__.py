"""rag_core: framework-agnostic, local-only multimodal RAG library.

Nothing in this package imports Django or FastAPI. Heavy ML dependencies
(torch, sentence-transformers) are imported lazily, only when a real model
backend is built, so the package is cheap to import everywhere.
"""

__version__ = "0.1.0"
