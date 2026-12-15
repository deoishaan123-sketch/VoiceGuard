from pydantic import BaseModel, Field

from app.services.replay_detection import ReplayDetectionStatus


class ReplayModelProvenance(BaseModel):
    model_id: str
    model_version: str
    artifact_sha256: str = Field(pattern="^[a-fA-F0-9]{64}$")
    training_data_id: str
    training_data_provenance: str
    evaluation_data_id: str
    evaluation_data_provenance: str


class ReplayAnalysisResponse(BaseModel):
    request_id: str
    status: ReplayDetectionStatus
    replay_score: float | None = Field(default=None, ge=0, le=1)
    score_name: str | None = None
    score_direction: str | None = None
    model: ReplayModelProvenance | None = None
    source_duration_seconds: float = Field(ge=0)
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)
    window_seconds: float = Field(gt=0)
    execution_device: str | None = None
    reason: str | None = None
