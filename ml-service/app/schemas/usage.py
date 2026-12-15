from datetime import datetime
from enum import Enum

from pydantic import BaseModel


class UsageScope(str, Enum):
    ACCOUNT = "account"
    GUEST = "guest"


class UsageResponse(BaseModel):
    scope: UsageScope
    plan: str | None = None
    used_checks: int
    monthly_limit: int
    remaining_checks: int
    reset_at: datetime | None = None
