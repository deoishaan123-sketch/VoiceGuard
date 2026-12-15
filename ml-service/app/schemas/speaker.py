from pydantic import BaseModel, Field


class SpeakerEnrollmentResponse(BaseModel):
    speaker_id: str
    enrollment_utterances: int = Field(ge=1)
    model_sha256: str
    created_at: str
    updated_at: str


class SpeakerVerificationResponse(BaseModel):
    speaker_id: str
    similarity: float
    threshold: float
    matched: bool
    model_sha256: str
    execution_provider: str
    enrollment_utterances: int = Field(ge=1)
