from __future__ import annotations

import smtplib
import ssl
import logging
from collections.abc import Callable
from email.message import EmailMessage
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response, status

from app.auth_security import hash_rate_limit_identifier
from app.schemas.auth import AuthCredentials, PasswordResetConfirmation, PasswordResetRequest, PublicAccount
from app.security import FixedWindowRateLimiter, enforce_rate_limit, rate_limit_key
from app.services.account_store import AccountRecord, AccountStore, DuplicateAccountError
from app.settings import Settings

logger = logging.getLogger(__name__)

def _normalize_email(email: str) -> str:
    return email.strip().lower()


def _public_account(account: AccountRecord) -> PublicAccount:
    return PublicAccount(
        account_id=account.account_id,
        email=account.email,
        created_at=account.created_at,
        plan=account.plan,
        role=account.role,
    )


def validate_origin(request: Request, settings: Settings) -> None:
    if request.headers.get("origin") not in settings.allow_origins:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Untrusted origin.")


def _set_session_cookie(response: Response, settings: Settings, token: str) -> None:
    response.set_cookie(
        key=settings.auth_cookie_name,
        value=token,
        max_age=settings.auth_session_ttl_seconds,
        httponly=True,
        secure=settings.auth_cookie_secure,
        samesite=settings.auth_cookie_samesite,
        path="/",
    )


def _clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.auth_cookie_name,
        httponly=True,
        secure=settings.auth_cookie_secure,
        samesite=settings.auth_cookie_samesite,
        path="/",
    )


def _send_password_reset_email(settings: Settings, email: str, token: str) -> None:
    if not settings.smtp_host or not settings.smtp_from_email:
        raise RuntimeError("Password reset email delivery is not configured.")

    reset_link = f"{settings.frontend_password_reset_url}?token={quote(token)}"
    message = EmailMessage()
    message["Subject"] = "Reset your VoiceGuard password"
    message["From"] = settings.smtp_from_email
    message["To"] = email
    message.set_content(
        "Use this link to reset your VoiceGuard password. "
        f"It expires in 15 minutes:\n\n{reset_link}\n\n"
        "If you did not request this, you can ignore this email."
    )
    context = ssl.create_default_context()
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as smtp:
        smtp.starttls(context=context)
        if settings.smtp_username:
            smtp.login(settings.smtp_username, settings.smtp_password or "")
        smtp.send_message(message)


def get_current_account(
    request: Request,
    settings: Settings,
    account_store_factory: Callable[[], AccountStore],
) -> AccountRecord | None:
    session_token = request.cookies.get(settings.auth_cookie_name)
    if not session_token:
        return None
    return account_store_factory().get_by_session(session_token)


def build_auth_router(
    settings: Settings,
    account_store_factory: Callable[[], AccountStore],
    rate_limiter: FixedWindowRateLimiter,
    password_reset_email_sender: Callable[[Settings, str, str], None] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

    def enforce_auth_limits(
        request: Request,
        email: str,
        *,
        scope: str,
        ip_limit: int,
        email_limit: int,
    ) -> None:
        enforce_rate_limit(
            rate_limiter,
            scope=f"{scope}_ip",
            key=rate_limit_key(request, None),
            max_requests=ip_limit,
            window_seconds=settings.api_rate_limit_window_seconds,
        )
        enforce_rate_limit(
            rate_limiter,
            scope=f"{scope}_email",
            key=hash_rate_limit_identifier(email),
            max_requests=email_limit,
            window_seconds=settings.api_rate_limit_window_seconds,
        )

    @router.post("/register", response_model=PublicAccount, status_code=status.HTTP_201_CREATED)
    def register(credentials: AuthCredentials, request: Request, response: Response) -> PublicAccount:
        validate_origin(request, settings)
        email = _normalize_email(str(credentials.email))
        enforce_auth_limits(
            request,
            email,
            scope="auth_register",
            ip_limit=settings.auth_register_rate_limit_per_window,
            email_limit=settings.auth_register_email_rate_limit_per_window,
        )
        try:
            account, token = account_store_factory().create_account(email, credentials.password)
        except DuplicateAccountError as error:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail="Account already exists."
            ) from error
        _set_session_cookie(response, settings, token)
        return _public_account(account)

    @router.post("/login", response_model=PublicAccount)
    def login(credentials: AuthCredentials, request: Request, response: Response) -> PublicAccount:
        validate_origin(request, settings)
        email = _normalize_email(str(credentials.email))
        enforce_auth_limits(
            request,
            email,
            scope="auth_login",
            ip_limit=settings.auth_login_rate_limit_per_window,
            email_limit=settings.auth_login_email_rate_limit_per_window,
        )
        account = account_store_factory().authenticate(email, credentials.password)
        if account is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials.")
        token = account_store_factory().create_session(account.account_id)
        _set_session_cookie(response, settings, token)
        return _public_account(account)

    @router.post("/password-reset/request", status_code=status.HTTP_202_ACCEPTED)
    def request_password_reset(
        payload: PasswordResetRequest,
        request: Request,
    ) -> dict[str, str]:
        validate_origin(request, settings)
        email = _normalize_email(str(payload.email))
        enforce_rate_limit(
            rate_limiter,
            scope="auth_password_reset_ip",
            key=rate_limit_key(request, None),
            max_requests=settings.password_reset_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )
        enforce_rate_limit(
            rate_limiter,
            scope="auth_password_reset_email",
            key=hash_rate_limit_identifier(email),
            max_requests=settings.password_reset_rate_limit_per_window,
            window_seconds=settings.api_rate_limit_window_seconds,
        )

        account = account_store_factory().get_by_email(email)
        if account is not None:
            if settings.smtp_host and settings.smtp_from_email:
                token = account_store_factory().create_password_reset_token(
                    account.account_id,
                    settings.password_reset_token_ttl_seconds,
                )
                sender = password_reset_email_sender or _send_password_reset_email
                try:
                    sender(settings, email, token)
                except (OSError, smtplib.SMTPException, RuntimeError):
                    logger.warning("Password reset email delivery failed.")

        return {"message": "If an account exists for that email, a reset link has been sent."}

    @router.post(
        "/password-reset/confirm",
        response_model=None,
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def confirm_password_reset(
        payload: PasswordResetConfirmation,
        request: Request,
    ) -> None:
        validate_origin(request, settings)
        if not account_store_factory().reset_password_with_token(payload.token, payload.password):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This password reset link is invalid or has expired.",
            )

    def current_account(request: Request) -> AccountRecord:
        account = get_current_account(request, settings, account_store_factory)
        if account is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
        return account

    @router.get("/me", response_model=PublicAccount)
    def me(request: Request) -> PublicAccount:
        account = current_account(request)
        return _public_account(account)

    @router.post("/logout", response_model=None, status_code=status.HTTP_204_NO_CONTENT)
    def logout(request: Request, response: Response) -> None:
        validate_origin(request, settings)
        session_token = request.cookies.get(settings.auth_cookie_name)
        if session_token:
            account_store_factory().revoke_session(session_token)
        _clear_session_cookie(response, settings)

    return router
