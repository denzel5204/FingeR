"""Role-based UI gating — env-var driven, no authentication."""
import os

ROLE_ADMIN = "admin"
ROLE_USER = "user"
_DEFAULT_ROLE = ROLE_ADMIN


def get_role() -> str:
    return os.getenv("APP_ROLE", _DEFAULT_ROLE).strip().lower()


def is_admin() -> bool:
    return get_role() == ROLE_ADMIN


def is_user() -> bool:
    return get_role() == ROLE_USER
