"""Deployment authentication and bounded API rate limiting."""

from __future__ import annotations

import hashlib
import hmac
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request, status

API_KEY_HEADER = "X-VoxGuard-API-Key"


def api_key_is_valid(
    configured_token: str | None,
    supplied_token: str | None,
) -> bool:
    if not configured_token:
        return True
    return bool(supplied_token) and hmac.compare_digest(
        configured_token,
        supplied_token,
    )


def require_api_key(
    configured_token: str | None,
    supplied_token: str | None,
) -> None:
    if not api_key_is_valid(configured_token, supplied_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API authentication required.",
            headers={"WWW-Authenticate": "API-Key"},
        )


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_seconds: int) -> None:
        self.retry_after_seconds = max(1, retry_after_seconds)
        super().__init__("Rate limit exceeded.")


class FixedWindowRateLimiter:
    """In-process limiter. Multi-worker deployments need shared rate-limit storage."""

    def __init__(self, clock=monotonic) -> None:
        self._clock = clock
        self._buckets: dict[str, tuple[float, int]] = {}
        self._lock = Lock()

    def check(self, key: str, max_requests: int, window_seconds: int) -> None:
        now = float(self._clock())

        with self._lock:
            bucket = self._buckets.get(key)

            if bucket is None or now - bucket[0] >= window_seconds:
                self._buckets[key] = (now, 1)
                return

            window_start, count = bucket

            if count >= max_requests:
                retry_after = int(max(1, window_seconds - (now - window_start)))
                raise RateLimitExceeded(retry_after)

            self._buckets[key] = (window_start, count + 1)


def rate_limit_key(request: Request, supplied_api_key: str | None) -> str:
    if supplied_api_key:
        digest = hashlib.sha256(
            supplied_api_key.encode("utf-8")
        ).hexdigest()[:16]
        return f"api:{digest}"

    if request.client and request.client.host:
        return f"ip:{request.client.host}"

    return "unknown"


def enforce_rate_limit(
    limiter: FixedWindowRateLimiter,
    *,
    scope: str,
    key: str,
    max_requests: int,
    window_seconds: int,
) -> None:
    try:
        limiter.check(
            f"{scope}:{key}",
            max_requests=max_requests,
            window_seconds=window_seconds,
        )
    except RateLimitExceeded as error:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded.",
            headers={
                "Retry-After": str(error.retry_after_seconds),
                "X-RateLimit-Limit": str(max_requests),
            },
        ) from error
