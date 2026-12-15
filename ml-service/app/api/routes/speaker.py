from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, File, Header, HTTPException, Request, Response, UploadFile, status

from app.api.routes.auth import get_current_account
from app.schemas.speaker import SpeakerEnrollmentResponse, SpeakerVerificationResponse
from app.security import (
    API_KEY_HEADER,
    FixedWindowRateLimiter,
    enforce_rate_limit,
    rate_limit_key,
    require_api_key,
)
from app.services.account_store import AccountStore
from app.services.audio_normalize import (
    AudioDecodeError,
    AudioDurationError,
    FFmpegUnavailableError,
    decode_and_normalize,
)
from app.services.speaker_profiles_sqlite import SpeakerProfileStore
from app.services.speaker_verification import (
    SpeakerProfile,
    SpeakerVerificationError,
    SpeakerVerificationService,
)
from app.settings import Settings

ALLOWED_SUFFIXES = {
    ".wav",
    ".flac",
    ".ogg",
    ".webm",
    ".mp3",
    ".m4a",
    ".aac",
}

SPEAKER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


async def _read_upload(
    request: Request,
    file: UploadFile,
    settings: Settings,
) -> bytes:
    content_length = request.headers.get("content-length")

    if content_length:
        try:
            declared = int(content_length)
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail="Invalid Content-Length header.",
            ) from error

        if declared > settings.max_upload_bytes + 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Audio upload is too large.",
            )

    filename = file.filename or "recording.bin"

    if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio file type.",
        )

    if file.content_type and not (
        file.content_type.startswith("audio/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=415,
            detail="The upload must contain audio.",
        )

    try:
        payload = await file.read(settings.max_upload_bytes + 1)
    finally:
        await file.close()

    if not payload:
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is empty.",
        )

    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail="Audio upload exceeds the size limit.",
        )

    return payload


def _normalize(
    payload: bytes,
    filename: str,
    settings: Settings,
):
    try:
        return decode_and_normalize(
            payload,
            filename,
            target_sample_rate=settings.canonical_sample_rate,
            maximum_duration_seconds=settings.max_source_duration_seconds,
            ffmpeg_path=settings.local_ffmpeg_path,
        )
    except AudioDurationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FFmpegUnavailableError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except AudioDecodeError:
        raise HTTPException(
            status_code=422,
            detail="The audio could not be safely decoded.",
        ) from None


def _validate_speaker_id(speaker_id: str) -> str:
    if not SPEAKER_ID_PATTERN.fullmatch(speaker_id):
        raise HTTPException(
            status_code=422,
            detail="speaker_id must contain 1-64 letters, digits, underscores, or hyphens.",
        )
    return speaker_id


def build_speaker_router(
    settings: Settings,
    verifier: SpeakerVerificationService,
    profile_store: SpeakerProfileStore,
    account_store_factory: Callable[[], AccountStore],
    api_auth_token: str | None = None,
    rate_limiter: FixedWindowRateLimiter | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/speakers", tags=["speaker-verification"])
    rate_limiter = rate_limiter or FixedWindowRateLimiter()

    @router.post("/{speaker_id}/enroll", response_model=SpeakerEnrollmentResponse)
    async def enroll_speaker(
        request: Request,
        speaker_id: str,
        files: list[UploadFile] = File(...),  # noqa: B008
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> SpeakerEnrollmentResponse:
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="speaker",
            key=rate_limit_key(request, api_key),
            max_requests=settings.speaker_verification_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )
        account = get_current_account(request, settings, account_store_factory)
        if account is None:
            raise HTTPException(status_code=401, detail="Authentication required.")

        speaker_id = _validate_speaker_id(speaker_id)

        if not (
            settings.speaker_enrollment_min_utterances
            <= len(files)
            <= settings.speaker_enrollment_max_utterances
        ):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Enrollment requires "
                    f"{settings.speaker_enrollment_min_utterances}-"
                    f"{settings.speaker_enrollment_max_utterances} audio files."
                ),
            )

        waveforms = []

        for file in files:
            payload = await _read_upload(request, file, settings)
            filename = file.filename or "recording.wav"
            normalized = _normalize(payload, filename, settings)
            waveforms.append(
                (torch_from_numpy(normalized.waveform), settings.canonical_sample_rate)
            )

        try:
            profile = verifier.enroll_from_waveforms(
                speaker_id,
                waveforms,
            )
            stored = profile_store.save(
                profile,
                model_sha256=verifier.model_sha256,
                account_id=account.account_id,
            )
        except SpeakerVerificationError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            ) from error

        return SpeakerEnrollmentResponse(
            speaker_id=stored.speaker_id,
            enrollment_utterances=stored.enrollment_utterances,
            model_sha256=stored.model_sha256,
            created_at=stored.created_at,
            updated_at=stored.updated_at,
        )

    @router.post("/{speaker_id}/verify", response_model=SpeakerVerificationResponse)
    async def verify_speaker(
        request: Request,
        speaker_id: str,
        file: UploadFile = File(...),  # noqa: B008
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> SpeakerVerificationResponse:
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="speaker",
            key=rate_limit_key(request, api_key),
            max_requests=settings.speaker_verification_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )
        account = get_current_account(request, settings, account_store_factory)
        if account is None:
            raise HTTPException(status_code=401, detail="Authentication required.")

        speaker_id = _validate_speaker_id(speaker_id)

        try:
            stored = profile_store.get(
                speaker_id,
                account_id=account.account_id,
                expected_model_sha256=verifier.model_sha256,
            )
        except SpeakerVerificationError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            ) from error

        if stored is None:
            raise HTTPException(
                status_code=404,
                detail="Speaker profile was not found.",
            )

        payload = await _read_upload(request, file, settings)
        filename = file.filename or "recording.wav"
        normalized = _normalize(payload, filename, settings)

        try:
            result = verifier.verify(
                SpeakerProfile(
                    speaker_id=stored.speaker_id,
                    embedding=stored.embedding,
                    enrollment_utterances=stored.enrollment_utterances,
                ),
                torch_from_numpy(normalized.waveform),
                settings.canonical_sample_rate,
            )
        except SpeakerVerificationError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            ) from error

        return SpeakerVerificationResponse(
            speaker_id=result.speaker_id,
            similarity=result.similarity,
            threshold=result.threshold,
            matched=result.matched,
            model_sha256=result.model_sha256,
            execution_provider=result.execution_provider,
            enrollment_utterances=stored.enrollment_utterances,
        )

    @router.delete("/{speaker_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_speaker(
        request: Request,
        speaker_id: str,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ) -> Response:
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="speaker",
            key=rate_limit_key(request, api_key),
            max_requests=settings.speaker_verification_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )
        account = get_current_account(request, settings, account_store_factory)
        if account is None:
            raise HTTPException(status_code=401, detail="Authentication required.")

        speaker_id = _validate_speaker_id(speaker_id)
        if not profile_store.delete(speaker_id, account_id=account.account_id):
            raise HTTPException(status_code=404, detail="Speaker profile was not found.")

        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return router


def torch_from_numpy(waveform):
    import torch

    return torch.from_numpy(waveform).unsqueeze(0)
