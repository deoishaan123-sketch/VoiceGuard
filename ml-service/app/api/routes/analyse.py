from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, Header, HTTPException, Query, Request, Response, UploadFile, status

from app.api.routes.auth import get_current_account
from app.auth_security import generate_guest_identifier, hash_guest_identifier
from app.inference.model_registry import ModelRegistry
from app.models.model_manager import ModelManager
from app.schemas.analysis import AnalysisResponse
from app.schemas.auth import AccountPlan
from app.schemas.history import AnalysisHistoryDetail, AnalysisHistoryListResponse, AnalysisHistorySummary
from app.schemas.usage import UsageResponse, UsageScope
from app.security import (
    API_KEY_HEADER,
    FixedWindowRateLimiter,
    enforce_rate_limit,
    rate_limit_key,
    require_api_key,
)
from app.services.account_store import AccountRecord, AccountStore, UsageLimitExceeded, UsageReservation
from app.services.analysis_history_store import AnalysisHistoryStore
from app.services.analysis_service import AnalysisTimeoutError, AudioAnalysisService
from app.services.audio_normalize import AudioDecodeError, AudioDurationError, FFmpegUnavailableError
from app.services.verification import VerificationWorkflow
from app.settings import Settings, get_settings

ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".webm", ".mp3", ".m4a", ".aac"}
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
GUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43}$")


@lru_cache
def get_registry() -> ModelRegistry:
    settings = get_settings()
    return ModelRegistry(settings.model_manifest_path, settings.model_root)


@lru_cache
def get_runtime() -> ModelManager:
    settings = get_settings()
    return ModelManager(
        get_registry(),
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )


def _session_id(request: Request) -> str:
    candidate = request.headers.get("x-session-id", "")
    return candidate if SESSION_ID_PATTERN.fullmatch(candidate) else str(uuid4())


def _monthly_limit(settings: Settings, account: AccountRecord | None) -> int:
    if account is None:
        return settings.monthly_voice_check_limit_guest
    return {
        AccountPlan.FREE: settings.monthly_voice_check_limit_free,
        AccountPlan.PLUS: settings.monthly_voice_check_limit_plus,
        AccountPlan.PRO: settings.monthly_voice_check_limit_pro,
    }[account.plan]


def _guest_identity(request: Request, settings: Settings) -> tuple[str, bool]:
    token = request.cookies.get(settings.guest_cookie_name)
    if token and GUEST_ID_PATTERN.fullmatch(token):
        return hash_guest_identifier(token), False
    return hash_guest_identifier(generate_guest_identifier()), True


def _set_guest_cookie(response: Response, settings: Settings, token: str) -> None:
    response.set_cookie(
        key=settings.guest_cookie_name,
        value=token,
        max_age=settings.guest_cookie_max_age_seconds,
        httponly=True,
        secure=settings.auth_cookie_secure,
        samesite=settings.auth_cookie_samesite,
        path="/",
    )


def _retry_after(reset_at: datetime) -> str:
    return str(max(1, int((reset_at - datetime.now(UTC)).total_seconds())))


async def _read_validated_upload(request: Request, file: UploadFile, settings: Settings) -> tuple[bytes, str]:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            declared_length = int(content_length)
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from error
        if declared_length > settings.max_upload_bytes + 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio upload is too large.")
    filename = file.filename or "recording.bin"
    if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Unsupported audio file type.")
    if file.content_type and not (
        file.content_type.startswith("audio/") or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(status_code=415, detail="The upload must contain audio.")
    try:
        payload = await file.read(settings.max_upload_bytes + 1)
    finally:
        await file.close()
    if not payload:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio upload exceeds the size limit.")
    return payload, filename


def build_analyse_router(
    settings: Settings,
    runtime: ModelManager,
    verification_workflow: VerificationWorkflow,
    rate_limiter: FixedWindowRateLimiter | None = None,
    account_store_factory: Callable[[], AccountStore] | None = None,
    analysis_history_store_factory: Callable[[], AnalysisHistoryStore] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["analysis"])
    service = AudioAnalysisService(settings, runtime, verification_workflow)
    rate_limiter = rate_limiter or FixedWindowRateLimiter()
    account_store_factory = account_store_factory or (
        lambda: AccountStore(
            settings.account_database_path,
            settings.auth_session_ttl_seconds,
        )
    )
    analysis_history_store_factory = analysis_history_store_factory or (
        lambda: AnalysisHistoryStore(settings.account_database_path)
    )

    @router.post("/analyze", response_model=AnalysisResponse)
    async def analyze(
        request: Request,
        response: Response,
        file: UploadFile = File(...),  # noqa: B008
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> AnalysisResponse:
        require_api_key(settings.api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="analyze",
            key=rate_limit_key(request, api_key),
            max_requests=settings.analyze_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )
        payload, filename = await _read_validated_upload(request, file, settings)
        account = get_current_account(request, settings, account_store_factory)
        store = account_store_factory()
        if account is not None:
            scope = UsageScope.ACCOUNT.value
            identity = account.account_id
        else:
            scope = UsageScope.GUEST.value
            guest_identity, should_set_cookie = _guest_identity(request, settings)
            identity = guest_identity
            if should_set_cookie:
                guest_token = generate_guest_identifier()
                _set_guest_cookie(response, settings, guest_token)
                identity = hash_guest_identifier(guest_token)
        try:
            reservation = store.reserve_usage(scope, identity, _monthly_limit(settings, account))
        except UsageLimitExceeded as error:
            limit = _monthly_limit(settings, account)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Your {limit}-analysis allowance is exhausted. Try again after the 24-hour reset.",
                headers={"Retry-After": _retry_after(error.reset_at)},
            ) from error

        reservation_to_release: UsageReservation | None = reservation
        try:
            try:
                result = await service.analyze(
                    payload, filename, request.state.request_id, _session_id(request)
                )
            except AudioDurationError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            except FFmpegUnavailableError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            except AudioDecodeError as error:
                raise HTTPException(
                    status_code=422, detail="The audio could not be safely decoded."
                ) from error
            except AnalysisTimeoutError as error:
                raise HTTPException(status_code=504, detail=str(error)) from error
            if account is not None:
                analysis_history_store_factory().save(account.account_id, result)
            store.commit_usage(reservation)
            reservation_to_release = None
            return result
        finally:
            if reservation_to_release is not None:
                store.release_usage(reservation_to_release)

    def authenticated_account(request: Request) -> AccountRecord:
        account = get_current_account(request, settings, account_store_factory)
        if account is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
        return account

    @router.get("/history", response_model=AnalysisHistoryListResponse)
    def history(
        request: Request,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> AnalysisHistoryListResponse:
        require_api_key(settings.api_auth_token, api_key)
        account = authenticated_account(request)
        records = analysis_history_store_factory().list_for_account(
            account.account_id, limit=page_size, offset=(page - 1) * page_size
        )
        return AnalysisHistoryListResponse(
            items=[
                AnalysisHistorySummary(
                    analysis_id=record.analysis_id,
                    created_at=record.created_at,
                    status=record.status,
                    risk_level=record.risk_level,
                    raw_spoof_score=record.raw_spoof_score,
                )
                for record in records.records
            ],
            page=page,
            page_size=page_size,
            total=records.total,
        )

    @router.get("/history/{analysis_id}", response_model=AnalysisHistoryDetail)
    def history_detail(
        analysis_id: str,
        request: Request,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> AnalysisHistoryDetail:
        require_api_key(settings.api_auth_token, api_key)
        account = authenticated_account(request)
        record = analysis_history_store_factory().get_for_account(account.account_id, analysis_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")
        return AnalysisHistoryDetail(
            analysis_id=record.analysis_id,
            created_at=record.created_at,
            status=record.status,
            risk_level=record.risk_level,
            raw_spoof_score=record.raw_spoof_score,
            response=record.response,
        )

    @router.get("/usage", response_model=UsageResponse, response_model_exclude_none=True)
    def usage(
        request: Request,
        response: Response,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> UsageResponse:
        require_api_key(settings.api_auth_token, api_key)
        account = get_current_account(request, settings, account_store_factory)
        store = account_store_factory()
        if account is not None:
            scope = UsageScope.ACCOUNT
            identity = account.account_id
            plan = account.plan.value
        else:
            scope = UsageScope.GUEST
            plan = None
            identity, should_set_cookie = _guest_identity(request, settings)
            if should_set_cookie:
                guest_token = generate_guest_identifier()
                _set_guest_cookie(response, settings, guest_token)
                identity = hash_guest_identifier(guest_token)
        limit = _monthly_limit(settings, account)
        snapshot = store.get_usage(scope.value, identity, limit)
        return UsageResponse(
            scope=scope,
            plan=plan,
            used_checks=snapshot.used_checks,
            monthly_limit=limit,
            remaining_checks=max(0, limit - snapshot.used_checks - snapshot.reserved_checks),
            reset_at=snapshot.reset_at,
        )

    return router
