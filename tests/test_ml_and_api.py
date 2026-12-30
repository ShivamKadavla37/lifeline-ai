import json
import warnings
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.services.llm_service import LLMService
from app.services.ml_service import MLService


def test_models_load_without_version_warnings():
    settings = Settings()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        service = MLService(settings)
    assert all(service.model_status().values()), service.load_errors
    bad_warnings = [
        w for w in caught
        if "InconsistentVersionWarning" in type(w.message).__name__
        or "older version of XGBoost" in str(w.message)
    ]
    assert not bad_warnings, [str(w.message) for w in bad_warnings]


def test_metrics_json_and_model_card_exist():
    metrics_path = Path("models/metrics.json")
    card_path = Path("ml/MODEL_CARD.md")
    assert metrics_path.exists()
    assert card_path.exists()

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    for key in ("alzheimers", "diabetes", "cancer"):
        assert key in data
        test_metrics = data[key]["test_metrics"]
        for metric in ("roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "brier_score"):
            assert 0.0 <= test_metrics[metric] <= 1.0
        assert len(data[key]["cv_comparison"]) == 4


def test_endpoints_and_explainability(tmp_path):
    from app.db import configure_database, init_db
    from main import app

    configure_database(f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}")
    init_db()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert all(health.json()["models"].values())

    metrics = client.get("/api/v1/models/metrics")
    assert metrics.status_code == 200
    assert set(metrics.json().keys()) >= {"alzheimers", "diabetes", "cancer"}

    with patch("app.main.llm_service.get_disease_insights") as mock_insights:
        mock_insights.return_value = (
            {
                "health_impact": "Test impact.",
                "risk_factors": ["Factor A"],
                "recommendations": ["Action A"],
            },
            "mocked",
        )

        alz = client.post(
            "/api/v1/predict/alzheimers",
            json={
                "age": 75,
                "cognitive_test_score": 45,
                "family_history": "Yes",
                "genetic_risk_apoe4": "Yes",
            },
        )
        assert alz.status_code == 200
        body = alz.json()
        assert body["model_name"]
        assert len(body["feature_contributions"]) == 4
        assert body["feature_contributions"][0]["bar_pct"] == 100

        diab = client.post(
            "/api/v1/predict/diabetes",
            json={"age": 52, "glucose": 165, "diabetes_pedigree_function": 0.9, "bmi": 32.0},
        )
        assert diab.status_code == 200
        assert len(diab.json()["feature_contributions"]) == 4

        cancer = client.post(
            "/api/v1/predict/cancer",
            json={
                "age": 60,
                "gender": "Male",
                "smoking": "Yes",
                "genetic_risk": "High",
                "physical_activity": 1.5,
                "alcohol_intake": 4.0,
                "cancer_history": "Yes",
                "height": 175,
                "weight": 82,
            },
        )
        assert cancer.status_code == 200
        assert len(cancer.json()["feature_contributions"]) == 8

        html_res = client.post(
            "/predict-diabetes",
            data={"Age": "52", "Glucose": "165", "DiabetesPedigreeFunction": "0.9", "BMI": "32.0"},
        )
        assert html_res.status_code == 200
        assert "Why the Model Predicted This" in html_res.text


def test_validation_rejects_bad_inputs():
    from main import app

    client = TestClient(app)
    assert client.post(
        "/api/v1/predict/diabetes",
        json={"age": 40, "glucose": 100, "diabetes_pedigree_function": 0.3},
    ).status_code == 422
    assert client.post(
        "/api/v1/predict/alzheimers",
        json={"age": 200, "cognitive_test_score": 50, "family_history": "No", "genetic_risk_apoe4": "No"},
    ).status_code == 422


def test_llm_json_extractor_handles_reasoning_and_unfenced():
    svc = LLMService(Settings(openrouter_api_key="", openrouter_key_env_var=""))
    raw = (
        '<think>Let me craft careful JSON...</think>\n'
        'Here is the summary:\n'
        '{"health_impact": "Impacts blood sugar.", "risk_factors": ["Glucose"], "recommendations": ["Exercise"]}'
    )
    parsed = svc._extract_json_block(raw)
    assert parsed is not None
    assert parsed["health_impact"] == "Impacts blood sugar."
    assert parsed["risk_factors"] == ["Glucose"]
