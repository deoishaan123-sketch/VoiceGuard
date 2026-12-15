"""Promote an existing account to admin without creating credentials."""

from __future__ import annotations

import argparse

from app.services.account_store import AccountStore
from app.settings import get_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Promote an existing VoiceGuard account to admin.")
    parser.add_argument("--email", required=True, help="Email address of the existing account.")
    args = parser.parse_args()

    settings = get_settings()
    email = args.email.strip().lower()
    store = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds)
    account = store.get_by_email(email)
    if account is None:
        parser.error("No existing account matches that email; refusing to create an account.")

    updated = store.promote_to_admin(email)
    if updated is None:
        parser.error("The account disappeared before it could be promoted.")

    print(f"Admin role provisioned for {updated.email}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
