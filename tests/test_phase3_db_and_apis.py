import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from app.db import configure_database, init_db
from app.services.export_service import _safe_csv_cell


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_lifeline.db"
    configure_database(f"sqlite:///{db_file.as_posix()}")
    init_db()
    from main import app

    with TestClient(app) as test_client:
        yield test_client


def _make_sample_pdf(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 750
    for line in lines:
        c.drawString(72, y, line)
        y -= 20
    c.save()
    return buf.getvalue()


def test_history_analytics_compare_and_exports(client: TestClient):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["database_backend"] == "sqlite"
    assert health.json()["database_ok"] is True

    with patch("app.main.llm_service.get_disease_insights") as mock_insights:
        mock_insights.return_value = (
            {
                "health_impact": "Elevated blood glucose affects metabolism.",
                "risk_factors": ["High glucose", "High BMI"],
                "recommendations": ["Consult a doctor", "Monitor HbA1c"],
            },
            "mocked",
        )
        r1 = client.post(
            "/api/v1/predict/diabetes",
            json={"age": 52, "glucose": 170, "diabetes_pedigree_function": 0.9, "bmi": 32.5},
        )
        r2 = client.post(
            "/api/v1/predict/diabetes",
            json={"age": 32, "glucose": 92, "diabetes_pedigree_function": 0.2, "height": 175, "weight": 68},
        )
    assert r1.status_code == 200 and r2.status_code == 200
    id1 = r1.json()["prediction_id"]
    id2 = r2.json()["prediction_id"]
    assert isinstance(id1, int) and isinstance(id2, int) and id1 != id2

    hist = client.get("/api/v1/history?disease=diabetes")
    assert hist.status_code == 200
    assert hist.json()["count"] == 2

    analytics = client.get("/api/v1/analytics")
    assert analytics.status_code == 200
    assert analytics.json()["total_predictions"] == 2
    assert analytics.json()["by_disease"]["diabetes"]["count"] == 2
    assert len(analytics.json()["trend"]) == 2

    cmp_res = client.get(f"/api/v1/compare?id1={id1}&id2={id2}")
    assert cmp_res.status_code == 200
    assert "probability_delta" in cmp_res.json()

    csv_res = client.get("/api/v1/export/csv")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert "Diabetes" in csv_res.text

    pdf_all = client.get("/api/v1/export/pdf")
    assert pdf_all.status_code == 200
    assert pdf_all.content.startswith(b"%PDF")

    pdf_one = client.get(f"/api/v1/export/pdf/{id1}")
    assert pdf_one.status_code == 200
    assert pdf_one.content.startswith(b"%PDF")

    del_res = client.delete(f"/api/v1/history/{id2}")
    assert del_res.status_code == 200
    assert client.get(f"/api/v1/history/{id2}").status_code == 404


def test_report_upload_pdf_txt_and_reject_image(client: TestClient):
    pdf_bytes = _make_sample_pdf(
        [
            "Patient Health Report",
            "Age: 54",
            "Fasting Glucose: 148 mg/dL",
            "Height: 170 cm",
            "Weight: 78 kg",
        ]
    )
    up_pdf = client.post(
        "/api/v1/reports/upload",
        files={"file": ("lab_report.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_pdf.status_code == 200
    body = up_pdf.json()
    assert body["suggested_disease"] == "diabetes"
    assert body["extracted_metrics"]["age"] == 54
    assert body["extracted_metrics"]["glucose"] == 148.0
    assert body["extracted_metrics"]["bmi"] == 26.99

    txt_bytes = b"Age: 62\nGender: Male\nSmoking: Yes\nGenetic Risk: High\nPhysical Activity: 2\nAlcohol Intake: 4\nCancer History: No\n"
    up_txt = client.post(
        "/api/v1/reports/upload",
        files={"file": ("screening.txt", txt_bytes, "text/plain")},
    )
    assert up_txt.status_code == 200
    assert up_txt.json()["suggested_disease"] == "cancer"
    assert up_txt.json()["extracted_metrics"]["smoking"] == "Yes"

    bad_img = client.post(
        "/api/v1/reports/upload",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert bad_img.status_code == 415

    bad_ext = client.post(
        "/api/v1/reports/upload",
        files={"file": ("script.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 415

    listed = client.get("/api/v1/reports")
    assert listed.status_code == 200
    assert listed.json()["count"] == 2


def test_chat_persistence_with_mocked_llm(client: TestClient):
    with patch("app.main.llm_service.chat") as mock_chat:
        mock_chat.return_value = {"text": "Stay hydrated and consult a physician.", "sources": []}
        resp = client.post("/api/chat", json={"message": "Tips for mild fever?", "session_id": "sess-1"})
    assert resp.status_code == 200

    sessions = client.get("/api/v1/chat/sessions")
    assert sessions.status_code == 200
    assert sessions.json()["count"] == 1
    assert sessions.json()["items"][0]["session_id"] == "sess-1"
    assert "Tips for mild fever?" in sessions.json()["items"][0]["title"]

    renamed = client.put("/api/v1/chat/sessions/sess-1", json={"title": "Fever Advice"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Fever Advice"
    assert client.get("/api/v1/chat/sessions").json()["items"][0]["title"] == "Fever Advice"

    hist = client.get("/api/v1/chat/history?session_id=sess-1")
    assert hist.status_code == 200
    items = hist.json()["items"]
    assert len(items) == 2
    assert items[0]["role"] == "user"
    assert items[1]["role"] == "assistant"

    deleted = client.delete("/api/v1/chat/sessions/sess-1")
    assert deleted.status_code == 200
    assert client.get("/api/v1/chat/sessions").json()["count"] == 0
    assert client.get("/api/v1/chat/history?session_id=sess-1").json()["count"] == 0


def test_csv_formula_injection_neutralized():
    assert _safe_csv_cell("=CMD|' /C calc'!A0").startswith("'")
    assert _safe_csv_cell("+1+1").startswith("'")
    assert _safe_csv_cell("@SUM(A1)").startswith("'")
    assert _safe_csv_cell("normal text") == "normal text"
