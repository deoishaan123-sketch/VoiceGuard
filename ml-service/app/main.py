from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.admin import build_admin_router
from app.api.routes.analyse import build_analyse_router, get_runtime
from app.api.routes.auth import build_auth_router
from app.api.routes.fused import build_fused_router
from app.api.routes.health import build_health_router
from app.api.routes.live import build_live_router
from app.api.routes.replay import build_replay_router
from app.api.routes.speaker import build_speaker_router
from app.api.routes.verifications import build_verifications_router
from app.inference.model_registry import ModelRegistry
from app.models.model_manager import ModelManager
from app.security import FixedWindowRateLimiter
from app.services.account_store import AccountStore
from app.services.analysis_history_store import AnalysisHistoryStore
from app.services.live import LiveInferenceProvider, LiveSessionService
from app.services.live_b0 import build_live_inference_provider
from app.services.replay_detection import BeamformerReplayDetectionService
from app.services.speaker_profiles_sqlite import SpeakerProfileStore
from app.services.speaker_verification import SpeakerVerificationService
from app.services.verification import VerificationWorkflow
from app.services.verification_sqlite import SqliteVerificationProvider
from app.settings import get_settings
from app.utils.logging import RequestContextMiddleware, configure_logging


def create_app(
    settings=None,
    runtime: ModelManager | None = None,
    verification_workflow: VerificationWorkflow | None = None,
    live_inference_provider: LiveInferenceProvider | None = None,
    speaker_verification_service: SpeakerVerificationService | None = None,
    speaker_profile_store: SpeakerProfileStore | None = None,
    replay_service: BeamformerReplayDetectionService | None = None,
    account_store: AccountStore | None = None,
    analysis_history_store: AnalysisHistoryStore | None = None,
    password_reset_email_sender=None,
) -> FastAPI:
    """Build the API; optional dependencies make the HTTP contract testable."""

    settings = settings or get_settings()
    runtime = runtime or get_runtime()
    verification_workflow = verification_workflow or VerificationWorkflow(
        ttl_seconds=settings.verification_ttl_seconds,
        external_callback_token=settings.external_verification_callback_token,
        provider=SqliteVerificationProvider(
            settings.verification_database_path,
            settings.verification_ttl_seconds,
        ),
    )
    rate_limiter = FixedWindowRateLimiter()
    account_store_lock = Lock()
    resolved_account_store = account_store
    analysis_history_store_lock = Lock()
    resolved_analysis_history_store = analysis_history_store

    def get_account_store() -> AccountStore:
        nonlocal resolved_account_store
        if resolved_account_store is None:
            with account_store_lock:
                if resolved_account_store is None:
                    resolved_account_store = AccountStore(
                        settings.account_database_path,
                        settings.auth_session_ttl_seconds,
                    )
        return resolved_account_store

    def get_analysis_history_store() -> AnalysisHistoryStore:
        nonlocal resolved_analysis_history_store
        if resolved_analysis_history_store is None:
            with analysis_history_store_lock:
                if resolved_analysis_history_store is None:
                    resolved_analysis_history_store = AnalysisHistoryStore(settings.account_database_path)
        return resolved_analysis_history_store

    speaker_verification_service = speaker_verification_service or SpeakerVerificationService(
        settings.speaker_verification_model_path,
        expected_sha256=settings.speaker_verification_model_sha256,
        threshold=settings.speaker_verification_threshold,
        minimum_samples=24000,
    )
    speaker_profile_store = speaker_profile_store or SpeakerProfileStore(
        settings.speaker_profile_database_path
    )

    live_sessions = LiveSessionService(
        settings,
        provider=live_inference_provider or build_live_inference_provider(settings, runtime),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Models are verified and loaded once per process, never on the request path.
        runtime.warmup()
        if replay_service is not None:
            replay_service.warmup()
        yield

    configure_logging()
    application = FastAPI(title=settings.api_title, version="0.1.0", docs_url="/docs", lifespan=lifespan)

    @application.exception_handler(HTTPException)
    async def http_exception(request: Request, error: HTTPException) -> JSONResponse:
        message = str(error.detail)
        return JSONResponse(
            status_code=error.status_code,
            content={
                "detail": message,
                "request_id": getattr(request.state, "request_id", None),
                "error": {"code": f"HTTP_{error.status_code}", "message": message},
            },
            headers=error.headers,
        )

    application.add_middleware(RequestContextMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allow_origins,
        allow_credentials=True,
        # Keep this list in sync with the public API rather than allowing every
        # method. OPTIONS is included so credentialed browser preflights are
        # explicitly permitted as well.
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID", "X-Session-ID", "X-VoxGuard-API-Key"],
    )
    application.include_router(build_health_router(runtime, settings))
    application.include_router(
        build_auth_router(
            settings,
            get_account_store,
            rate_limiter,
            password_reset_email_sender=password_reset_email_sender,
        )
    )
    application.include_router(build_admin_router(settings, get_account_store))
    application.include_router(
        build_analyse_router(
            settings,
            runtime,
            verification_workflow,
            rate_limiter,
            get_account_store,
            get_analysis_history_store,
        )
    )
    application.include_router(
        build_verifications_router(
            verification_workflow,
            settings.api_auth_token,
            rate_limiter,
            settings.api_rate_limit_window_seconds,
            settings.verification_rate_limit_per_window,
        )
    )
    application.include_router(
        build_live_router(
            live_sessions,
            settings.api_auth_token,
            rate_limiter,
            settings.api_rate_limit_window_seconds,
            settings.live_rate_limit_per_window,
            settings.live_inference_enabled,
        )
    )
    application.include_router(
        build_speaker_router(
            settings,
            speaker_verification_service,
            speaker_profile_store,
            get_account_store,
            settings.api_auth_token,
            rate_limiter,
        )
    )
    if replay_service is not None:
        application.include_router(build_replay_router(settings, replay_service, rate_limiter))
    application.include_router(
        build_fused_router(
            settings,
            runtime,
            verification_workflow,
            replay_service,
            speaker_verification_service,
            speaker_profile_store,
            get_account_store,
            rate_limiter,
        )
    )
    return application


_settings = get_settings()
_replay_registry = ModelRegistry(_settings.model_manifest_path, _settings.model_root)
_replay_service = BeamformerReplayDetectionService(_replay_registry)
app = create_app(_settings, replay_service=_replay_service)
