"""Authentication service handling login and session verification."""

from sample_repo.token_validator import sign_payload, verify_token_signature
from sample_repo.user_store import get_user_by_id


class AuthService:
    """Authenticates users and validates active sessions."""

    def __init__(self, secret: str = "dev-secret"):
        self.secret = secret

    def issue_token(self, user_id: str, timestamp: int) -> str:
        payload = f"{user_id}.{timestamp}"
        sig = sign_payload(payload, self.secret)
        return f"{payload}.{sig}"

    def authenticate_request(self, token: str) -> dict:
        claims = verify_token_signature(token, self.secret)
        user = get_user_by_id(claims["user_id"])
        if not user or not user.get("active"):
            raise PermissionError("Inactive or unknown user")
        return user
