import ipaddress
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOCAL_DEVELOPMENT_CORS_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://localhost:3000",
)


_DNS_LABEL_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")


def _canonicalize_frontend_origin(origin: str) -> str:
    if any(character.isspace() for character in origin) or "?" in origin or "#" in origin:
        raise ValueError(f"Invalid frontend origin: {origin!r}.")
    try:
        parsed = urlsplit(origin)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ValueError(f"Invalid frontend origin: {origin!r}.") from error
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or not hostname
        or parsed.netloc.endswith(":")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
    ):
        raise ValueError(f"Invalid frontend origin: {origin!r}.")

    hostname = hostname.lower()
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        if (
            not hostname.isascii()
            or hostname.endswith(".")
            or any(not _DNS_LABEL_PATTERN.fullmatch(label) for label in hostname.split("."))
        ):
            raise ValueError(f"Invalid frontend origin: {origin!r}.")

    if port == (443 if parsed.scheme == "https" else 80):
        port = None
    host = f"[{hostname}]" if ":" in hostname else hostname
    return f"{parsed.scheme}://{host}{f':{port}' if port is not None else ''}"


def _validate_frontend_allowed_origins(value: str | None) -> str | None:
    if value is None:
        return None

    origins = [origin.strip() for origin in value.split(",")]
    if not origins or any(not origin or origin == "*" for origin in origins):
        raise ValueError("VOXGUARD_FRONTEND_ALLOWED_ORIGINS must contain exact origins.")

    canonical_origins = [_canonicalize_frontend_origin(origin) for origin in origins]
    if len(set(canonical_origins)) != len(canonical_origins):
        raise ValueError("VOXGUARD_FRONTEND_ALLOWED_ORIGINS must not contain duplicates.")

    return ",".join(canonical_origins)


class Settings(BaseSettings):
    """Runtime configuration. All defaults bind the demo to the local machine."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="VOXGUARD_", extra="ignore")

    api_title: str = "VoiceGuard ML Service"
    api_auth_token: str | None = None
    api_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    auth_register_rate_limit_per_window: int = Field(default=5, ge=1, le=1000)
    auth_login_rate_limit_per_window: int = Field(default=10, ge=1, le=1000)
    auth_register_email_rate_limit_per_window: int = Field(default=5, ge=1, le=1000)
    auth_login_email_rate_limit_per_window: int = Field(default=10, ge=1, le=1000)
    password_reset_rate_limit_per_window: int = Field(default=5, ge=1, le=1000)
    password_reset_token_ttl_seconds: int = Field(default=900, ge=60, le=3600)
    smtp_host: str | None = None
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_from_email: str | None = None
    frontend_password_reset_url: str = "http://localhost:5173/reset-password"
    frontend_allowed_origins: str | None = None
    account_database_path: Path = PROJECT_ROOT / "ml-service" / "data" / "voxguard_accounts.sqlite3"
    auth_session_ttl_seconds: int = Field(default=86_400, ge=60, le=2_592_000)
    auth_cookie_name: str = "voxguard_session"
    auth_cookie_secure: bool = True
    auth_cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    guest_cookie_name: str = "voxguard_guest"
    guest_cookie_max_age_seconds: int = Field(default=31_536_000, ge=86_400, le=2_592_000_000)
    monthly_voice_check_limit_free: int = Field(default=10, ge=1, le=100000)
    monthly_voice_check_limit_guest: int = Field(default=10, ge=1, le=100000)
    monthly_voice_check_limit_plus: int = Field(default=10, ge=1, le=100000)
    monthly_voice_check_limit_pro: int = Field(default=10, ge=1, le=100000)
    analyze_rate_limit_per_window: int = Field(default=30, ge=1, le=10000)
    verification_rate_limit_per_window: int = Field(default=60, ge=1, le=10000)
    speaker_verification_rate_limit_per_window: int = Field(default=30, ge=1, le=10000)
    speaker_enrollment_min_utterances: int = Field(default=3, ge=1, le=20)
    speaker_enrollment_max_utterances: int = Field(default=10, ge=1, le=20)
    live_rate_limit_per_window: int = Field(default=30, ge=1, le=10000)
    max_upload_bytes: int = 16 * 1024 * 1024
    max_source_duration_seconds: float = 45.0
    canonical_sample_rate: int = 16_000
    max_inference_windows: int = 3
    min_window_hop_samples: int = 16_000
    inference_timeout_seconds: float = 30.0
    max_concurrent_inferences: int = 1
    local_ffmpeg_path: str = "ffmpeg"
    live_session_max_duration_seconds: int = Field(default=1800, ge=60, le=3600)
    live_session_retention_seconds: int = Field(default=300, ge=0, le=86400)
    live_max_chunk_bytes: int = Field(default=256 * 1024, ge=1024, le=1024 * 1024)
    live_rolling_buffer_seconds: float = Field(default=8.0, ge=1.5, le=30.0)
    live_update_voiced_samples: int = Field(default=8_000, ge=1, le=24_000)
    live_smoothing_alpha: float = Field(default=0.6, gt=0, le=1)
    live_inference_enabled: bool = False
    verification_ttl_seconds: int = Field(default=300, ge=1, le=3600)
    verification_database_path: Path = PROJECT_ROOT / "ml-service" / "data" / "voxguard_verifications.sqlite3"
    speaker_profile_database_path: Path = (
        PROJECT_ROOT / "ml-service" / "data" / "voxguard_speaker_profiles.sqlite3"
    )
    speaker_verification_model_path: Path = (
        PROJECT_ROOT
        / "models"
        / "speaker_verification"
        / "wespeaker_ecapa512_lm"
        / "voxceleb_ECAPA512_LM.onnx"
    )
    speaker_verification_model_sha256: str = (
        "D71B85D9B48058EF68004F04F1B78ACEBEFB9DFCF542E19B976A12A5AD1F10B0"
    )
    speaker_verification_threshold: float = 0.509819
    # No default means the external callback endpoint is disabled until a deployment
    # provides this secret through its environment.
    external_verification_callback_token: str | None = None
    model_manifest_path: Path = PROJECT_ROOT / "models" / "MODEL_MANIFEST.json"
    model_root: Path = PROJECT_ROOT / "models"
    risk_policy_config_path: Path = PROJECT_ROOT / "ml-service" / "config" / "sih26104_b0_risk_policy_v1.json"
    fusion_policy_config_path: Path = (
        PROJECT_ROOT / "ml-service" / "config" / "sih26104_fusion_policy_v1.json"
    )

    _validate_origins = field_validator("frontend_allowed_origins")(
        _validate_frontend_allowed_origins
    )

    @model_validator(mode="after")
    def validate_cross_site_cookie_security(self) -> "Settings":
        if self.auth_cookie_samesite == "none" and not self.auth_cookie_secure:
            raise ValueError("VOXGUARD_AUTH_COOKIE_SAMESITE=none requires VOXGUARD_AUTH_COOKIE_SECURE=true.")
        return self

    @property
    def min_voiced_duration_seconds(self) -> float:
        """Minimum voiced duration required before AASIST-L short-window construction."""

        # Keep this tied to the model adapter so the quality gate and short-input
        # construction policy cannot drift apart.
        from app.inference.antispoof import AASISTL

        return AASISTL.minimum_voiced_samples / self.canonical_sample_rate

    @property
    def live_minimum_voiced_samples(self) -> int:
        """Live eligibility is locked to the same frozen T1.5 sample minimum."""

        from app.inference.antispoof import AASISTL

        return AASISTL.minimum_voiced_samples

    @property
    def allow_origins(self) -> tuple[str, ...]:
        """Exact frontend origins accepted by CORS and state-changing auth routes."""

        if self.frontend_allowed_origins is None:
            return LOCAL_DEVELOPMENT_CORS_ORIGINS
        return tuple(origin.strip() for origin in self.frontend_allowed_origins.split(","))


@lru_cache
def get_settings() -> Settings:
    return Settings()
