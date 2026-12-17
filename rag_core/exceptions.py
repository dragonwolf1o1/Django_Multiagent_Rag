"""Exception hierarchy. Messages on InvalidDocument are safe to show end users."""

from __future__ import annotations


class RAGError(Exception):
    """Base class for all expected rag_core failures."""


class InvalidDocument(RAGError):
    """Permanent failure caused by the input (bad type, too large, corrupt, ...).

    The message is written for end users and never contains internals.
    """


class UpstreamUnavailable(RAGError):
    """Transient failure of a dependency (Qdrant, Ollama). Safe to retry."""


class ConfigurationError(RAGError):
    """The deployment is misconfigured (e.g. embedding dimension changed)."""
