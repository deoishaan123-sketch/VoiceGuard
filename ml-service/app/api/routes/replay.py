from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, File, Header, HTTPException, Request, UploadFile

from app.inference.model_registry import ModelRegistry
from app.schemas.replay import ReplayAnalysisResponse, ReplayModelProvenance
from app.security import (
    API_KEY_HEADER,
    FixedWindowRateLimiter,
    enforce_rate_limit,
    rate_limit_key,
    require_api_key,
)
from app.services.replay_audio import (
    ReplayAudioChannelsError,
    ReplayAudioDecodeError,
    ReplayAudioDurationError,
    decode_replay_audio,
)
from app.services.replay_detection import (
    REPLAY_CHANNELS,
    REPLAY_SAMPLE_RATE,
    REPLAY_WINDOW_SAMPLES,
    BeamformerReplayDetectionService,
    ReplayDetectionInput,
    ReplayDetectionStatus,
)
from app.settings import Settings, get_settings

ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".webm", ".mp3", ".m4a", ".aac"}
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@lru_cache
def get_replay_registry() -> ModelRegistry:
    settings = get_settings()
    return ModelRegistry(settings.model_manifest_path, settings.model_root)


async def _read_validated_upload(
    request: Request,
    file: UploadFile,
    settings: Settings,
) -> tuple[bytes, str]:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            declared_length = int(content_length)
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from error
        if declared_length > settings.max_upload_bytes + 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio upload is too large.")

    filename = file.filename or "replay-audio.bin"
    if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Unsupported audio file type.")

    if file.content_type and not (
        file.content_type.startswith("audio/")
        or file.content_type == "application/octet-stream"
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


def build_replay_router(
    settings: Settings,
    replay_service: BeamformerReplayDetectionService,
    rate_limiter: FixedWindowRateLimiter | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["replay-analysis"])
    rate_limiter = rate_limiter or FixedWindowRateLimiter()

    @router.post("/replay-analyze", response_model=ReplayAnalysisResponse)
    async def replay_analyze(
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> ReplayAnalysisResponse:
        require_api_key(settings.api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="replay-analyze",
            key=rate_limit_key(request, api_key),
            max_requests=settings.analyze_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )

        if not replay_service.ready:
            raise HTTPException(
                status_code=503,
                detail=replay_service.diagnostic or "The replay detector is not ready.",
            )

        payload, filename = await _read_validated_upload(request, file, settings)

        try:
            waveform, source_duration = decode_replay_audio(
                payload,
                filename,
                target_sample_rate=REPLAY_SAMPLE_RATE,
                required_channels=REPLAY_CHANNELS,
                maximum_duration_seconds=settings.max_source_duration_seconds,
                ffmpeg_path=settings.local_ffmpeg_path,
            )
        except ReplayAudioChannelsError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ReplayAudioDurationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ReplayAudioDecodeError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        result = replay_service.detect(
            ReplayDetectionInput(
                waveform=waveform,
                sample_rate=REPLAY_SAMPLE_RATE,
                source_duration_seconds=source_duration,
            )
        )

        model = (
            ReplayModelProvenance(
                model_id=result.model.model_id,
                model_version=result.model.model_version,
                artifact_sha256=result.model.artifact_sha256,
                training_data_id=result.model.training_data_id,
                training_data_provenance=result.model.training_data_provenance,
                evaluation_data_id=result.model.evaluation_data_id,
                evaluation_data_provenance=result.model.evaluation_data_provenance,
            )
            if result.model
            else None
        )

        status_code = 200
        if result.status is ReplayDetectionStatus.MODEL_UNAVAILABLE:
            status_code = 503
        elif result.status is ReplayDetectionStatus.INSUFFICIENT_EVIDENCE:
            status_code = 422

        response = ReplayAnalysisResponse(
            request_id=getattr(request.state, "request_id", ""),
            status=result.status,
            replay_score=result.replay_score,
            score_name=result.score_name,
            score_direction=result.score_direction,
            model=model,
            source_duration_seconds=source_duration,
            sample_rate=REPLAY_SAMPLE_RATE,
            channels=REPLAY_CHANNELS,
            window_seconds=REPLAY_WINDOW_SAMPLES / REPLAY_SAMPLE_RATE,
            execution_device=replay_service.execution_device,
            reason=result.reason,
        )

        if status_code != 200:
            raise HTTPException(status_code=status_code, detail=response.reason or response.status)

        return response

    return router
