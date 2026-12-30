from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.db import configure_database, init_db


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_auth.db"
    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    from main import app

    with TestClient(app) as test_client:
        yield test_client


def test_full_auth_lifecycle_and_user_isolation(client: TestClient):
    # Initially unauthenticated (200 clean JSON, no console 401 noise)
    me_guest = client.get("/api/v1/auth/me")
    assert me_guest.status_code == 200
    assert me_guest.json() == {"authenticated": False, "user": None}
    assert client.put("/api/v1/auth/profile", json={"username": "abc", "email": "a@b.com"}).status_code == 401

    # Register user A (must NOT auto-login)
    reg_a = client.post(
        "/api/v1/auth/register",
        json={"username": "Shivam", "email": "shivam@example.com", "password": "password123"},
    )
    assert reg_a.status_code == 201
    assert reg_a.json()["registered"] is True
    assert reg_a.json()["authenticated"] is False
    assert "lifeline_session" not in reg_a.cookies
    assert reg_a.json()["user"]["username"] == "Shivam"
    assert client.get("/api/v1/auth/me").json() == {"authenticated": False, "user": None}

    # Explicit login required after registration
    login_a = client.post(
        "/api/v1/auth/login",
        json={"email": "shivam@example.com", "password": "password123", "remember_me": True},
    )
    assert login_a.status_code == 200
    assert "lifeline_session" in login_a.cookies
    assert client.get("/api/v1/auth/me").json()["authenticated"] is True

    # Duplicate email/username rejected
    dup = client.post(
        "/api/v1/auth/register",
        json={"username": "OtherName", "email": "SHIVAM@example.com", "password": "password123"},
    )
    assert dup.status_code == 409

    dup_user = client.post(
        "/api/v1/auth/register",
        json={"username": "shivam", "email": "other@example.com", "password": "password123"},
    )
    assert dup_user.status_code == 409

    # Prediction scoped to user A
    with patch("app.main.llm_service.get_disease_insights") as mock_insights:
        mock_insights.return_value = ({"health_impact": "x", "risk_factors": ["a"], "recommendations": ["b"]}, "mocked")
        pred_a = client.post(
            "/api/v1/predict/diabetes",
            json={"age": 50, "glucose": 150, "diabetes_pedigree_function": 0.7, "bmi": 30.0},
        )
    assert pred_a.status_code == 200
    pred_id = pred_a.json()["prediction_id"]
    assert client.get("/api/v1/history").json()["count"] == 1

    # Profile + preferences update
    upd = client.put("/api/v1/auth/profile", json={"username": "ShivamUpdated", "email": "shivam2@example.com"})
    assert upd.status_code == 200
    assert upd.json()["user"]["username"] == "ShivamUpdated"

    pref = client.put(
        "/api/v1/auth/preferences",
        json={"emailNotifications": False, "researchUpdates": True, "securityAlerts": True},
    )
    assert pref.status_code == 200
    assert pref.json()["user"]["preferences"]["researchUpdates"] is True

    # Password change
    assert client.put(
        "/api/v1/auth/password",
        json={"current_password": "wrong", "new_password": "newpassword456"},
    ).status_code == 401
    assert client.put(
        "/api/v1/auth/password",
        json={"current_password": "password123", "new_password": "newpassword456"},
    ).status_code == 200

    # Logout revokes session; guest cannot see or delete user A's prediction (IDOR protection)
    assert client.post("/api/v1/auth/logout").status_code == 200
    assert client.get("/api/v1/auth/me").json()["authenticated"] is False
    assert client.get("/api/v1/history").json()["count"] == 0
    assert client.get(f"/api/v1/history/{pred_id}").status_code == 404
    assert client.delete(f"/api/v1/history/{pred_id}").status_code == 404
    assert client.get(f"/api/v1/export/pdf/{pred_id}").status_code == 404

    # Old password fails, new password works
    assert client.post(
        "/api/v1/auth/login",
        json={"email": "shivam2@example.com", "password": "password123"},
    ).status_code == 401
    login_ok = client.post(
        "/api/v1/auth/login",
        json={"email": "shivam2@example.com", "password": "newpassword456", "remember_me": True},
    )
    assert login_ok.status_code == 200
    assert client.get("/api/v1/history").json()["count"] == 1

    # Account deletion cascades and blocks login
    assert client.request("DELETE", "/api/v1/auth/account", json={"password": "wrong"}).status_code == 401
    assert client.request("DELETE", "/api/v1/auth/account", json={"password": "newpassword456"}).status_code == 200
    assert client.get("/api/v1/auth/me").json()["authenticated"] is False
    assert client.post(
        "/api/v1/auth/login",
        json={"email": "shivam2@example.com", "password": "newpassword456"},
    ).status_code == 401
