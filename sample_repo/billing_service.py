"""Billing service depending on authenticated user sessions."""

from sample_repo.auth_service import AuthService


class BillingService:
    """Computes invoice totals for authenticated users."""

    def __init__(self, auth: AuthService):
        self.auth = auth

    def calculate_invoice(self, token: str, items: list[float]) -> float:
        user = self.auth.authenticate_request(token)
        subtotal = sum(items)
        if user["role"] == "admin":
            return round(subtotal * 0.9, 2)
        return round(subtotal, 2)
