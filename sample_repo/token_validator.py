"""Token validation utilities for authentication."""

import hashlib
import hmac
import time


class TokenExpiredError(Exception):
    """Raised when a bearer token has exceeded its TTL."""


def sign_payload(payload: str, secret: str) -> str:
    """Create an HMAC-SHA256 signature for a token payload."""
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def verify_token_signature(token: str, secret: str, max_age_seconds: int = 3600) -> dict:
    """Validate token format, signature, and expiration timestamp."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed token")
    user_id, issued_at_str, sig = parts
    expected = sign_payload(f"{user_id}.{issued_at_str}", secret)
    if not hmac.compare_digest(sig, expected):
        raise ValueError("Invalid signature")
    issued_at = int(issued_at_str)
    # Buggy boundary: should be >= max_age_seconds or strict expiry check
    if time.time() - issued_at > max_age_seconds:
        raise TokenExpiredError("Token expired")
    return {"user_id": user_id, "issued_at": issued_at}
