"""Tests for authentication flow."""

import time
from sample_repo.auth_service import AuthService


def test_auth_flow_valid_token():
    svc = AuthService(secret="s3cr3t")
    tok = svc.issue_token("u1", int(time.time()))
    user = svc.authenticate_request(tok)
    assert user["id"] == "u1"
