"""Live-call WebSocket contract for real-time anti-spoof monitoring."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Header, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from pydantic import ValidationError

from app.schemas.live import LiveChunkMessage, LiveSocketEvent, LiveStartRequest, LiveStopRequest
from app.security import (
    API_KEY_HEADER,
    FixedWindowRateLimiter,
    api_key_is_valid,
    enforce_rate_limit,
    rate_limit_key,
    require_api_key,
)
from app.services.live import (
    LiveBackpressureError,
    LiveChunkOrderingError,
    LiveChunkValidationError,
    LiveSessionNotFoundError,
    LiveSessionService,
    LiveSessionStateError,
)

LIVE_INFERENCE_DISABLED_MESSAGE = "Live inference is disabled."


def build_live_router(
    service: LiveSessionService,
    api_auth_token: str | None = None,
    rate_limiter: FixedWindowRateLimiter | None = None,
    rate_limit_window_seconds: int = 60,
    rate_limit_per_window: int = 30,
    live_inference_enabled: bool = False,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/live", tags=["live"])
    rate_limiter = rate_limiter or FixedWindowRateLimiter()

    def ensure_live_inference_enabled() -> None:
        if not live_inference_enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=LIVE_INFERENCE_DISABLED_MESSAGE,
            )

    @router.post("/start", status_code=status.HTTP_201_CREATED)
    def start_live_session(
        request: Request,
        body: LiveStartRequest,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ):
        ensure_live_inference_enabled()
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="live",
            key=rate_limit_key(request, api_key),
            max_requests=rate_limit_per_window,
            window_seconds=rate_limit_window_seconds,
        )
        owner = rate_limit_key(request, api_key)
        return service.start(body.call_id, owner)

    @router.post("/stop")
    def stop_live_session(
        request: Request,
        body: LiveStopRequest,
        api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    ):
        ensure_live_inference_enabled()
        require_api_key(api_auth_token, api_key)
        enforce_rate_limit(
            rate_limiter,
            scope="live",
            key=rate_limit_key(request, api_key),
            max_requests=rate_limit_per_window,
            window_seconds=rate_limit_window_seconds,
        )
        owner = rate_limit_key(request, api_key)
        try:
            return service.stop(body.session_id, owner)
        except LiveSessionNotFoundError as error:
            raise HTTPException(status_code=404, detail="Live session was not found.") from error

    @router.websocket("/{session_id}")
    async def live_socket(websocket: WebSocket, session_id: str) -> None:
        if not live_inference_enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=LIVE_INFERENCE_DISABLED_MESSAGE,
            )
        if not api_key_is_valid(
            api_auth_token,
            websocket.headers.get(API_KEY_HEADER),
        ):
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="API authentication required.",
            )
            return

        await websocket.accept()
        try:
            connected = service.connect(session_id)
            await websocket.send_json(LiveSocketEvent(type="session", session=connected).model_dump(mode="json"))
        except (LiveSessionNotFoundError, LiveSessionStateError, LiveBackpressureError):
            await websocket.send_json(LiveSocketEvent(type="error", code="SESSION_UNAVAILABLE").model_dump(mode="json"))
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        try:
            while True:
                try:
                    chunk = LiveChunkMessage.model_validate(await websocket.receive_json())
                    result = await asyncio.to_thread(service.accept_chunk, session_id, chunk)
                    if hasattr(result, "window_index"):
                        event = LiveSocketEvent(type="analysis", analysis=result)
                    else:
                        event = LiveSocketEvent(type="state", session=result)
                    await websocket.send_json(event.model_dump(mode="json"))
                except (ValidationError, LiveChunkValidationError):
                    await websocket.send_json(LiveSocketEvent(type="error", code="MALFORMED_CHUNK").model_dump(mode="json"))
                except LiveBackpressureError:
                    await websocket.send_json(LiveSocketEvent(type="error", code="BACKPRESSURE").model_dump(mode="json"))
                except LiveChunkOrderingError:
                    await websocket.send_json(LiveSocketEvent(type="error", code="CHUNK_OUT_OF_ORDER").model_dump(mode="json"))
                except LiveSessionStateError:
                    await websocket.send_json(LiveSocketEvent(type="error", code="SESSION_STOPPED").model_dump(mode="json"))
                    await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                    return
        except WebSocketDisconnect:
            service.disconnect(session_id)

    return router
