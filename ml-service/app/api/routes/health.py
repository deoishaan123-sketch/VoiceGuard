from datetime import UTC, datetime

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.inference.model_registry import ModelRegistry
from app.inference.runtime import InferenceRuntime
from app.schemas.analysis import ReadinessResponse
from app.services.risk_policy import load_risk_policy
from app.settings import Settings


def build_health_router(runtime: InferenceRuntime, settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["health"])

    @router.get("/health")
    def health() -> dict[str, str | bool | None]:
        return {**runtime.status, "model_manifest_version": runtime.manifest_version}

    @router.get("/ready")
    def ready() -> JSONResponse:
        body = {**runtime.status, "model_manifest_version": runtime.manifest_version}
        return JSONResponse(status_code=200 if runtime.ready else 503, content=body)

    @router.get("/readiness", response_model=ReadinessResponse)
    def readiness() -> ReadinessResponse:
        """Return reviewed deployment identity only; no diagnostics or configuration are exposed."""

        registry = ModelRegistry(settings.model_manifest_path, settings.model_root)
        manifest = registry.manifest
        checkpoint = registry.artifact("aasist_l_checkpoint")
        policy = load_risk_policy(settings.risk_policy_config_path)
        return ReadinessResponse(
            service_status="READY" if runtime.ready else "NOT_READY",
            api_version="v1",
            deployed_model_version=str(manifest["models"]["aasist_l"]["version"]),
            deployed_model_sha256=str(checkpoint.sha256),
            manifest_verified=manifest.get("verification_state") == "LOCAL_ARTIFACTS_VERIFIED",
            risk_policy_version=policy.policy_version,
            minimum_voiced_samples=settings.live_minimum_voiced_samples,
            timestamp=datetime.now(UTC),
        )

    return router
