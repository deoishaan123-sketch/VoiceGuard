"""Reset an existing account password without creating or changing an account."""

from __future__ import annotations

import argparse
import getpass

from app.auth_security import PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH, validate_password
from app.services.account_store import AccountStore
from app.settings import get_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset an existing VoiceGuard account password.")
    parser.add_argument("--email", required=True, help="Email address of the existing account.")
    args = parser.parse_args()

    email = args.email.strip().lower()
    settings = get_settings()
    store = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds)
    if store.get_by_email(email) is None:
        parser.error("No existing account matches that email; refusing to create an account.")

    password = getpass.getpass(
        f"New password ({PASSWORD_MIN_LENGTH}-{PASSWORD_MAX_LENGTH} characters): "
    )
    confirmation = getpass.getpass("Confirm new password: ")
    if password != confirmation:
        parser.error("Passwords do not match.")
    try:
        validate_password(password)
    except ValueError as error:
        parser.error(str(error))

    if not store.reset_password_for_account(email, password):
        parser.error("The account disappeared before its password could be reset.")

    print(f"Password reset for existing account {email}; all sessions were revoked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
