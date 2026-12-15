from __future__ import annotations

import asyncio
from collections.abc import Callable

import torch
from fastapi import APIRouter, File, Header, HTTPException, Query, Request, UploadFile

from app.api.routes.analyse import _read_validated_upload, _session_id
from app.api.routes.auth import get_current_account
from app.schemas.analysis import PreventionDecision
from app.schemas.fusion import FusionAnalysisResponse, FusionEvidence
from app.security import (
    API_KEY_HEADER,
    FixedWindowRateLimiter,
    enforce_rate_limit,
    rate_limit_key,
    require_api_key,
)
from app.services.account_store import AccountStore
from app.services.analysis_service import AnalysisTimeoutError, AudioAnalysisService
from app.services.audio_normalize import (
    AudioDecodeError,
    AudioDurationError,
    FFmpegUnavailableError,
    decode_and_normalize,
)
from app.services.fusion_policy import FusionDecision, default_fusion_policy
from app.services.fusion_service import FusionService
from app.services.replay_audio import (
    ReplayAudioChannelsError,
    ReplayAudioDecodeError,
    ReplayAudioDurationError,
    decode_replay_audio,
)
from app.services.replay_detection import (
    REPLAY_CHANNELS,
    REPLAY_SAMPLE_RATE,
    BeamformerReplayDetectionService,
    ReplayDetectionInput,
    ReplayDetectionResult,
    ReplayDetectionStatus,
)
from app.services.speaker_profiles_sqlite import SpeakerProfileStore
from app.services.speaker_verification import (
    SpeakerProfile,
    SpeakerVerificationError,
    SpeakerVerificationService,
)
from app.services.verification import VerificationWorkflow
from app.settings import Settings

SPEAKER_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


def build_fused_router(
    settings: Settings,
    runtime,
    verification_workflow: VerificationWorkflow,
    replay_service: BeamformerReplayDetectionService | None,
    speaker_verification_service: SpeakerVerificationService,
    speaker_profile_store: SpeakerProfileStore,
    account_store_factory: Callable[[], AccountStore],
    rate_limiter: FixedWindowRateLimiter | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["fused-analysis"])
    rate_limiter = rate_limiter or FixedWindowRateLimiter()

    b0_service = AudioAnalysisService(settings, runtime, verification_workflow)
    fusion_service = FusionService()

    @router.post("/fused-analyze", response_model=FusionAnalysisResponse)
    async def fused_analyze(
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        speaker_id: str | None = Query(default=None, pattern=SPEAKER_ID_PATTERN),
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> FusionAnalysisResponse:
        require_api_key(settings.api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="fused-analyze",
            key=rate_limit_key(request, api_key),
            max_requests=settings.analyze_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )

        account = None
        if speaker_id is not None:
            account = get_current_account(request, settings, account_store_factory)
            if account is None:
                raise HTTPException(status_code=401, detail="Authentication required.")

        payload, filename = await _read_validated_upload(request, file, settings)

        try:
            b0 = await b0_service.analyze(
                payload,
                filename,
                request.state.request_id,
                _session_id(request),
            )
        except AudioDurationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except FFmpegUnavailableError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except AudioDecodeError as error:
            raise HTTPException(
                status_code=422,
                detail="The audio could not be safely decoded.",
            ) from error
        except AnalysisTimeoutError as error:
            raise HTTPException(status_code=504, detail=str(error)) from error

        if replay_service is None:
            replay_result = ReplayDetectionResult(
                status=ReplayDetectionStatus.MODEL_UNAVAILABLE,
                reason="Replay detector is not configured.",
            )
        elif not replay_service.ready:
            replay_result = ReplayDetectionResult(
                status=ReplayDetectionStatus.MODEL_UNAVAILABLE,
                reason=replay_service.diagnostic or "Replay detector is not ready.",
            )
        else:
            try:
                waveform, source_duration = decode_replay_audio(
                    payload,
                    filename,
                    target_sample_rate=REPLAY_SAMPLE_RATE,
                    required_channels=REPLAY_CHANNELS,
                    maximum_duration_seconds=settings.max_source_duration_seconds,
                    ffmpeg_path=settings.local_ffmpeg_path,
                )
                replay_result = replay_service.detect(
                    ReplayDetectionInput(
                        waveform=waveform,
                        sample_rate=REPLAY_SAMPLE_RATE,
                        source_duration_seconds=source_duration,
                    )
                )
            except (
                ReplayAudioChannelsError,
                ReplayAudioDurationError,
                ReplayAudioDecodeError,
            ) as error:
                replay_result = ReplayDetectionResult(
                    status=ReplayDetectionStatus.INSUFFICIENT_EVIDENCE,
                    reason=str(error),
                )

        speaker_result = None

        if speaker_id is not None:
            try:
                stored = speaker_profile_store.get(
                    speaker_id,
                    account_id=account.account_id,
                    expected_model_sha256=speaker_verification_service.model_sha256,
                )
            except SpeakerVerificationError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error

            if stored is None:
                raise HTTPException(
                    status_code=404,
                    detail="Speaker profile was not found.",
                )

            try:
                normalized = await asyncio.to_thread(
                    decode_and_normalize,
                    payload,
                    filename,
                    target_sample_rate=settings.canonical_sample_rate,
                    maximum_duration_seconds=settings.max_source_duration_seconds,
                    ffmpeg_path=settings.local_ffmpeg_path,
                )

                speaker_result = await asyncio.to_thread(
                    speaker_verification_service.verify,
                    SpeakerProfile(
                        speaker_id=stored.speaker_id,
                        embedding=stored.embedding,
                        enrollment_utterances=stored.enrollment_utterances,
                    ),
                    torch.from_numpy(normalized.waveform).unsqueeze(0),
                    settings.canonical_sample_rate,
                )
            except AudioDurationError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            except FFmpegUnavailableError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            except AudioDecodeError as error:
                raise HTTPException(
                    status_code=422,
                    detail="The audio could not be safely decoded.",
                ) from error
            except SpeakerVerificationError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error

        fusion = fusion_service.evaluate(
            b0_decision=b0.prevention_decision,
            replay_result=replay_result,
            speaker_result=speaker_result,
        )

        verification = b0.verification
        if (
            fusion.decision is FusionDecision.STEP_UP_REQUIRED
            and b0.prevention_decision is PreventionDecision.ALLOW
        ):
            verification = verification_workflow.create_for_fusion_step_up(
                b0.analysis_id, fusion.policy_version, request.state.request_id
            )

        return FusionAnalysisResponse(
            request_id=b0.request_id,
            session_id=b0.session_id,
            analysis_id=b0.analysis_id,
            b0_prevention_decision=b0.prevention_decision.value,
            fusion_decision=fusion.decision,
            sensitive_action_allowed=fusion.decision.value == "ALLOW",
            evidence=FusionEvidence(
                policy_version=fusion.policy_version,
                replay_score=fusion.replay_score,
                replay_threshold=fusion.replay_threshold,
                replay_available=(
                    replay_result.status is ReplayDetectionStatus.SUFFICIENT_EVIDENCE
                ),
                speaker_id=speaker_result.speaker_id if speaker_result else None,
                speaker_similarity=(
                    speaker_result.similarity if speaker_result else None
                ),
                speaker_threshold=(
                    speaker_result.threshold if speaker_result else None
                ),
                speaker_matched=(
                    speaker_result.matched if speaker_result else None
                ),
                reasons=list(fusion.reasons),
            ),
            notice=default_fusion_policy().notice,
            verification=verification,
        )

    return router
