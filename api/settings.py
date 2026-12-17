"""API-layer settings (API_* env vars). Model/vector settings live in rag_core (RAG_*)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="API_", extra="ignore")

    env: Literal["development", "production", "test"] = "production"

    # ---- authentication: verifies JWTs minted by Django (djangorestframework-simplejwt) -----
    # HS*: the shared secret.  RS*/ES*: the PEM *public* key (Django keeps the private key).
    jwt_secret: SecretStr = SecretStr("")
    jwt_algorithm: Literal["HS256", "HS384", "HS512", "RS256", "ES256"] = "HS256"
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    jwt_leeway_s: int = 10
    user_id_claim: str = "user_id"

    # ---- network hardening ------------------------------------------------------------------
    allowed_hosts: str = "localhost,127.0.0.1"  # comma separated; Host header allow-list
    cors_origins: str = ""  # comma separated; empty => CORS disabled (same-origin / server calls)
    max_body_mb: int = 10
    hsts: bool = True  # only meaningful behind TLS termination
    docs_enabled: bool = False  # keep OpenAPI/Swagger off in production

    # ---- rate limiting (per user, per minute) -----------------------------------------------
    rate_limit_query_per_min: int = 20  # LLM-backed endpoints (expensive)
    rate_limit_search_per_min: int = 60
    redis_url: str | None = None  # shared limiter across workers; None => per-process memory

    @property
    def allowed_host_list(self) -> list[str]:
        return [h.strip() for h in self.allowed_hosts.split(",") if h.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_body_bytes(self) -> int:
        return self.max_body_mb * 1024 * 1024

    def validate_runtime(self) -> None:
        """Refuse to boot with an unsafe auth configuration."""
        secret = self.jwt_secret.get_secret_value()
        if not secret:
            raise RuntimeError("API_JWT_SECRET is not set; refusing to start without auth.")
        if self.jwt_algorithm.startswith("HS") and len(secret) < 32:
            raise RuntimeError("API_JWT_SECRET must be at least 32 characters for HS* algorithms.")
        if self.env == "production" and "*" in self.allowed_host_list:
            raise RuntimeError("API_ALLOWED_HOSTS must not contain '*' in production.")


@lru_cache
def get_api_settings() -> ApiSettings:
    return ApiSettings()
