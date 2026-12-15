from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.analysis import AnalysisResponse, AnalysisStatus, RiskLevel


class AnalysisHistorySummary(BaseModel):
    analysis_id: str
    created_at: datetime
    status: AnalysisStatus
    risk_level: RiskLevel
    raw_spoof_score: float | None = None


class AnalysisHistoryListResponse(BaseModel):
    items: list[AnalysisHistorySummary]
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total: int = Field(ge=0)


class AnalysisHistoryDetail(AnalysisHistorySummary):
    response: AnalysisResponse
