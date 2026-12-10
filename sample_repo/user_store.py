"""In-memory user store."""

_USERS = {
    "u1": {"id": "u1", "role": "admin", "active": True},
    "u2": {"id": "u2", "role": "viewer", "active": False},
}


def get_user_by_id(user_id: str) -> dict | None:
    """Return user record by ID."""
    return _USERS.get(user_id)
