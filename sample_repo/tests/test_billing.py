"""Tests for billing flow."""

import time
from sample_repo.auth_service import AuthService
from sample_repo.billing_service import BillingService


def test_billing_discount():
    auth = AuthService(secret="s3cr3t")
    billing = BillingService(auth)
    tok = auth.issue_token("u1", int(time.time()))
    assert billing.calculate_invoice(tok, [100.0]) == 90.0
