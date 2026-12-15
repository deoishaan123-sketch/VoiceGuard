"""Reusable account and role dependencies for authenticated API routes."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import HTTPException, Request, status

from app.api.routes.auth import get_current_account
from app.schemas.auth import AccountRole
from app.services.account_store import AccountRecord, AccountStore
from app.settings import Settings


def build_account_dependencies(
    settings: Settings,
    account_store_factory: Callable[[], AccountStore],
) -> tuple[Callable[[Request], AccountRecord], Callable[[Request], AccountRecord]]:
    """Create request dependencies bound to the trusted session/account store."""

    def authenticated_account(request: Request) -> AccountRecord:
        account = get_current_account(request, settings, account_store_factory)
        if account is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        return account

    def admin_account(request: Request) -> AccountRecord:
        account = authenticated_account(request)
        if account.role is not AccountRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Administrator access required.",
            )
        return account

    return authenticated_account, admin_account
