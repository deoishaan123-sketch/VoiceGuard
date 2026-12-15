"""REST endpoints for the additive, provider-agnostic verification handoff."""

from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException, Request, status

from app.schemas.verification import (
    CompleteVerificationRequest,
    CreateVerificationRequest,
    ExternalCallbackCompletionRequest,
    VerificationRecord,
)
from app.security import (
    API_KEY_HEADER,
    FixedWindowRateLimiter,
    enforce_rate_limit,
    rate_limit_key,
    require_api_key,
)
from app.services.verification import (
    ExternalCallbackAuthenticationError,
    ExternalCallbackUnavailableError,
    InvalidVerificationTransitionError,
    VerificationNotFoundError,
    VerificationNotRequiredError,
    VerificationWorkflow,
)


def _http_error(error: Exception) -> HTTPException:
    if isinstance(error, VerificationNotFoundError):
        return HTTPException(status_code=404, detail=str(error))
    if isinstance(error, VerificationNotRequiredError):
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, InvalidVerificationTransitionError):
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, ExternalCallbackUnavailableError):
        return HTTPException(status_code=503, detail=str(error))
    if isinstance(error, ExternalCallbackAuthenticationError):
        return HTTPException(status_code=401, detail="External verification callback authentication failed.")
    raise error


def build_verifications_router(
    workflow: VerificationWorkflow,
    api_auth_token: str | None = None,
    rate_limiter: FixedWindowRateLimiter | None = None,
    rate_limit_window_seconds: int = 60,
    rate_limit_per_window: int = 60,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/verifications", tags=["verifications"])
    rate_limiter = rate_limiter or FixedWindowRateLimiter()

    @router.post("", response_model=VerificationRecord, status_code=status.HTTP_201_CREATED)
    def create_verification(
        request: Request,
        body: CreateVerificationRequest,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> VerificationRecord:
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="verification",
            key=rate_limit_key(request, api_key),
            max_requests=rate_limit_per_window,
            window_seconds=rate_limit_window_seconds,
        )
        try:
            return workflow.create_for_analysis(body.analysis_id, request.state.request_id)
        except (
            VerificationNotFoundError,
            VerificationNotRequiredError,
            InvalidVerificationTransitionError,
            ExternalCallbackUnavailableError,
            ExternalCallbackAuthenticationError,
        ) as error:
            raise _http_error(error) from error

    @router.get("/{verification_id}", response_model=VerificationRecord)
    def get_verification(
        request: Request,
        verification_id: str,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> VerificationRecord:
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="verification",
            key=rate_limit_key(request, api_key),
            max_requests=rate_limit_per_window,
            window_seconds=rate_limit_window_seconds,
        )
        try:
            return workflow.get(verification_id, request.state.request_id)
        except (
            VerificationNotFoundError,
            VerificationNotRequiredError,
            InvalidVerificationTransitionError,
            ExternalCallbackUnavailableError,
            ExternalCallbackAuthenticationError,
        ) as error:
            raise _http_error(error) from error

    @router.post("/{verification_id}/complete", response_model=VerificationRecord)
    def complete_demo_verification(
        request: Request,
        verification_id: str,
        body: CompleteVerificationRequest,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> VerificationRecord:
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="verification",
            key=rate_limit_key(request, api_key),
            max_requests=rate_limit_per_window,
            window_seconds=rate_limit_window_seconds,
        )
        try:
            return workflow.complete_demo(verification_id, body.outcome, request.state.request_id)
        except (
            VerificationNotFoundError,
            VerificationNotRequiredError,
            InvalidVerificationTransitionError,
            ExternalCallbackUnavailableError,
            ExternalCallbackAuthenticationError,
        ) as error:
            raise _http_error(error) from error

    @router.post("/{verification_id}/external-callback", response_model=VerificationRecord)
    def complete_external_callback(
        request: Request,
        verification_id: str,
        body: ExternalCallbackCompletionRequest,
        callback_token: str | None = Header(default=None, alias="X-VoxGuard-Verification-Callback-Token"),
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> VerificationRecord:
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="verification",
            key=rate_limit_key(request, api_key),
            max_requests=rate_limit_per_window,
            window_seconds=rate_limit_window_seconds,
        )
        try:
            return workflow.complete_external_callback(
                verification_id, body.outcome, callback_token, request.state.request_id
            )
        except (
            VerificationNotFoundError,
            VerificationNotRequiredError,
            InvalidVerificationTransitionError,
            ExternalCallbackUnavailableError,
            ExternalCallbackAuthenticationError,
        ) as error:
            raise _http_error(error) from error

    return router
