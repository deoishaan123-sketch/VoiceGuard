from __future__ import annotations

import logging
import re
from datetime import datetime
from time import perf_counter
from uuid import uuid4

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("voxguard.api")
SAFE_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach an opaque request ID and log metadata only (never audio or filenames)."""

    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = safe_request_id(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        started = perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_complete request_id=%s method=%s path=%s status=%s duration_ms=%.3f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            (perf_counter() - started) * 1000,
        )
        return response


def safe_request_id(candidate: str | None) -> str:
    """Return a log-safe opaque request identifier, replacing invalid client input."""

    return candidate if candidate and SAFE_IDENTIFIER_PATTERN.fullmatch(candidate) else str(uuid4())


def log_prevention_decision(
    *,
    request_id: str,
    session_id: str,
    analysis_id: str,
    prevention_decision: str,
    risk_band: str,
    risk_action: str,
    policy_version: str,
    model_sha256: str | None,
    result_status: str,
) -> None:
    """Log the deterministic decision using safe correlation and provenance metadata only."""

    logger.info(
        "prevention_decision request_id=%s session_id=%s analysis_id=%s "
        "prevention_decision=%s risk_band=%s risk_action=%s policy_version=%s "
        "model_sha256=%s result_status=%s",
        request_id,
        session_id,
        analysis_id,
        prevention_decision,
        risk_band,
        risk_action,
        policy_version,
        model_sha256 or "none",
        result_status,
    )


def log_live_session_event(event: str, session_id: str, call_id: str, state: str) -> None:
    """Record opaque live-session lifecycle metadata; never include audio payloads or filenames."""

    logger.info("%s session_id=%s call_id=%s state=%s", event, session_id, call_id, state)


def log_verification_event(
    *,
    event: str,
    request_id: str,
    verification_id: str,
    analysis_id: str,
    session_id: str,
    prevention_decision: str,
    verification_status: str,
    provider: str,
    result_reason: str | None,
    policy_version: str,
    model_sha256: str | None,
    result_status: str,
    timestamp: datetime,
) -> None:
    """Log only non-sensitive verification handoff metadata."""

    logger.info(
        "%s request_id=%s verification_id=%s analysis_id=%s session_id=%s "
        "prevention_decision=%s verification_status=%s provider=%s result_reason=%s "
        "policy_version=%s model_sha256=%s result_status=%s timestamp=%s",
        event,
        request_id,
        verification_id,
        analysis_id,
        session_id,
        prevention_decision,
        verification_status,
        provider,
        result_reason or "none",
        policy_version,
        model_sha256 or "none",
        result_status,
        timestamp.isoformat(),
    )
