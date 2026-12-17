"""JWT verification. The API never issues tokens; it only verifies Django's.

Hardening: the accepted algorithm is pinned to configuration (no alg-confusion / "none"),
`exp` is mandatory, audience/issuer are enforced when configured, only *access* tokens are
accepted, and the user id must match a strict pattern before it is used to scope any query.
"""

from __future__ import annotations

from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from rag_core.assets import safe_id
from rag_core.exceptions import InvalidDocument

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True, slots=True)
class Principal:
    user_id: str


def _unauthorized() -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Invalid or expired credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_principal(
    request: Request, creds: HTTPAuthorizationCredentials | None = Depends(_bearer)
) -> Principal:
    cfg = request.app.state.api_settings
    if creds is None or creds.scheme.lower() != "bearer":
        raise _unauthorized()
    try:
        claims = jwt.decode(
            creds.credentials,
            cfg.jwt_secret.get_secret_value(),
            algorithms=[cfg.jwt_algorithm],
            audience=cfg.jwt_audience,
            issuer=cfg.jwt_issuer,
            leeway=cfg.jwt_leeway_s,
            options={"require": ["exp"]},
        )
    except jwt.PyJWTError:
        raise _unauthorized() from None

    if claims.get("token_type", "access") != "access":
        raise _unauthorized()
    raw_id = claims.get(cfg.user_id_claim)
    if raw_id is None or isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
        raise _unauthorized()
    try:
        return Principal(user_id=safe_id(raw_id, "user"))
    except InvalidDocument:
        raise _unauthorized() from None
