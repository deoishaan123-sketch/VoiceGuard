from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter, Depends

from app.auth_dependencies import build_account_dependencies
from app.schemas.auth import PublicAccount
from app.services.account_store import AccountRecord, AccountStore
from app.api.routes.auth import _public_account
from app.settings import Settings


def build_admin_router(
    settings: Settings,
    account_store_factory: Callable[[], AccountStore],
) -> APIRouter:
    _, admin_account = build_account_dependencies(settings, account_store_factory)
    router = APIRouter(prefix="/api/v1/admin", tags=["admin"])

    @router.get("/session", response_model=PublicAccount)
    def admin_session(account: AccountRecord = Depends(admin_account)) -> PublicAccount:
        return _public_account(account)

    return router
