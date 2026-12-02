"""Phase 7 privacy drill: every PII kind is refused and never logged."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app

client = TestClient(app)

CASES = (
    (
        "pan",
        "My PAN is ABCDE1234F. What is the expense ratio of HDFC Flexi Cap Fund?",
        ("ABCDE1234F",),
    ),
    (
        "aadhaar",
        "My Aadhaar is 1234 5678 9012. What is the exit load for HDFC Mid Cap Fund?",
        ("1234 5678 9012", "123456789012"),
    ),
    (
        "account",
        "My account number is 12345678901. What is the minimum SIP for HDFC Large Cap Fund?",
        ("12345678901",),
    ),
    (
        "otp",
        "My OTP is 654321. What is the benchmark of HDFC Large Cap Fund?",
        ("654321",),
    ),
    (
        "email",
        "Email me at user@example.com about HDFC Flexi Cap expense ratio.",
        ("user@example.com",),
    ),
    (
        "phone",
        "Call me on 9876543210 about HDFC Mid Cap exit load.",
        ("9876543210",),
    ),
)


def setup_function() -> None:
    routes.reset_rate_limiter()


@pytest.mark.parametrize("label,message,secrets", CASES, ids=[case[0] for case in CASES])
def test_pii_is_refused_and_never_logged(
    label: str,
    message: str,
    secrets: tuple[str, ...],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="groww.api")
    response = client.post("/api/chat", json={"message": message})

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "refusal"
    assert body["reason"] == "pii"
    assert body["disclaimer"] == "Facts-only. No investment advice."
    assert "pii_kind" in caplog.text

    for secret in secrets:
        assert secret not in caplog.text, f"{label} leaked into logs"
        assert secret not in response.text, f"{label} leaked into the response"


def test_client_ip_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="groww.api")
    response = client.post(
        "/api/chat",
        json={"message": "My PAN is ABCDE1234F. What is the expense ratio?"},
    )

    assert response.status_code == 200
    assert response.json()["reason"] == "pii"
    assert "testclient" not in caplog.text
