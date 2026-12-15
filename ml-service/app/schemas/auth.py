from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class AccountPlan(str, Enum):
    FREE = "free"
    PLUS = "plus"
    PRO = "pro"


class AccountRole(str, Enum):
    USER = "user"
    ADMIN = "admin"


class AuthCredentials(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=12, max_length=256)


class PasswordResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr


class PasswordResetConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=1, max_length=512)
    password: str = Field(min_length=12, max_length=256)


class PublicAccount(BaseModel):
    account_id: str
    email: EmailStr
    created_at: datetime
    plan: AccountPlan
    role: AccountRole