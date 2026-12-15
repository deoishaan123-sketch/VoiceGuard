from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.settings import LOCAL_DEVELOPMENT_CORS_ORIGINS, Settings


def settings_from_environment(monkeypatch, value: str | None = None) -> Settings:
    monkeypatch.delenv("VOXGUARD_FRONTEND_ALLOWED_ORIGINS", raising=False)
    if value is not None:
        monkeypatch.setenv("VOXGUARD_FRONTEND_ALLOWED_ORIGINS", value)
    return Settings(_env_file=None)


def test_default_origins_retain_local_development_values(monkeypatch) -> None:
    assert settings_from_environment(monkeypatch).allow_origins == LOCAL_DEVELOPMENT_CORS_ORIGINS


def test_one_configured_https_origin_is_accepted(monkeypatch) -> None:
    assert settings_from_environment(monkeypatch, "https://voiceguard.example").allow_origins == (
        "https://voiceguard.example",
    )


def test_production_frontend_origin_is_accepted(monkeypatch) -> None:
    assert settings_from_environment(
        monkeypatch,
        "https://voice-guard-gilt.vercel.app",
    ).allow_origins == ("https://voice-guard-gilt.vercel.app",)


def test_cross_site_cookies_require_secure_transport() -> None:
    settings = Settings(auth_cookie_samesite="none", auth_cookie_secure=True)
    assert settings.auth_cookie_samesite == "none"

    with pytest.raises(ValidationError, match="AUTH_COOKIE_SAMESITE"):
        Settings(auth_cookie_samesite="none", auth_cookie_secure=False)


def test_multiple_configured_origins_are_accepted(monkeypatch) -> None:
    assert settings_from_environment(
        monkeypatch,
        "https://voiceguard.example,https://www.voiceguard.example",
    ).allow_origins == (
        "https://voiceguard.example",
        "https://www.voiceguard.example",
    )


def test_configured_origins_replace_local_development_defaults(monkeypatch) -> None:
    origins = settings_from_environment(monkeypatch, "https://voiceguard.example").allow_origins
    assert origins == ("https://voiceguard.example",)
    assert not set(origins).intersection(LOCAL_DEVELOPMENT_CORS_ORIGINS)


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("HTTPS://VOICEGUARD.EXAMPLE", "https://voiceguard.example"),
        ("https://voiceguard.example:443", "https://voiceguard.example"),
        ("http://voiceguard.example:80", "http://voiceguard.example"),
        ("https://voiceguard.example:8443", "https://voiceguard.example:8443"),
        ("http://192.0.2.10", "http://192.0.2.10"),
        ("https://[2001:DB8::1]:443", "https://[2001:db8::1]"),
    ],
)
def test_origins_are_normalized_to_browser_serialization(
    monkeypatch,
    configured: str,
    expected: str,
) -> None:
    assert settings_from_environment(monkeypatch, configured).allow_origins == (expected,)


@pytest.mark.parametrize("value", ["https://voiceguard.example?", "https://voiceguard.example#"])
def test_empty_query_and_fragment_delimiters_are_rejected(monkeypatch, value: str) -> None:
    with pytest.raises(ValidationError):
        settings_from_environment(monkeypatch, value)


def test_duplicate_canonical_origins_are_rejected(monkeypatch) -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        settings_from_environment(
            monkeypatch,
            "HTTPS://VOICEGUARD.EXAMPLE,https://voiceguard.example:443",
        )


@pytest.mark.parametrize(
    "value",
    [
        "*",
        "https://voiceguard.example/path",
        "https://voiceguard.example?query=1",
        "https://voiceguard.example#fragment",
        "https://user:password@voiceguard.example",
        "ftp://voiceguard.example",
        "not-an-origin",
        "https://voiceguard.example:invalid",
        "https://voiceguard.example:65536",
        "https://bad_host.example",
        "https://-bad.example",
        "https://bad-.example",
        "https://[2001:db8::1",
    ],
)
def test_invalid_configured_origins_fail_safely(monkeypatch, value: str) -> None:
    with pytest.raises(ValidationError):
        settings_from_environment(monkeypatch, value)


def test_explicitly_empty_origins_fail_safely(monkeypatch) -> None:
    with pytest.raises(ValidationError):
        settings_from_environment(monkeypatch, "")
