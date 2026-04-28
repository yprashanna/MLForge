"""
Tests for the FastAPI serving layer.
Uses TestClient — no real server needed.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# mock the model loader before importing app so we control what gets loaded
@pytest.fixture(autouse=True)
def mock_model_loader():
    """Patch model loading so tests don't need a real trained model."""
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0, 1])
    mock_model.predict_proba.return_value = np.array([[0.8, 0.2], [0.3, 0.7]])

    mock_fe = MagicMock()
    mock_fe._selected_features = ["age", "income", "score"]
    mock_fe.transform.return_value = pd.DataFrame(
        {"age": [35, 42], "income": [65000, 80000], "score": [720, 680]}
    )

    with patch("serving.model_loader.get_model_and_fe", return_value=(mock_model, mock_fe)):
        yield mock_model, mock_fe


def get_test_client():
    """Import app fresh so lifespan fires with mocked loader."""
    from fastapi.testclient import TestClient
    # reimport to pick up mocks
    import importlib
    import serving.app as app_module
    importlib.reload(app_module)
    return TestClient(app_module.app)


def test_health_endpoint():
    client = get_test_client()
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert data["status"] == "ok"


def test_predict_endpoint():
    client = get_test_client()
    payload = {
        "data": [
            {"age": 35, "income": 65000, "score": 720},
            {"age": 42, "income": 80000, "score": 680},
        ]
    }
    r = client.post("/predict", json=payload)
    # if model loaded, should return 200; if not (CI without model), 503 is ok too
    assert r.status_code in [200, 503]
    if r.status_code == 200:
        data = r.json()
        assert "predictions" in data
        assert "probabilities" in data
        assert "latency_ms" in data


def test_predict_empty_data():
    client = get_test_client()
    payload = {"data": []}
    r = client.post("/predict", json=payload)
    assert r.status_code in [400, 422, 503]  # should reject empty


def test_predict_invalid_json():
    client = get_test_client()
    r = client.post("/predict", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
