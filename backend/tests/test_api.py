"""
API tests for health and predict endpoints.
"""
import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.get_json()
    assert data == {"ok": True}


def test_predict_valid(client):
    payload = {
        "variance": 3.6216,
        "skewness": 8.6661,
        "curtosis": -2.8073,
        "entropy": -0.44699,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.get_json()
    assert "prediction" in data
    assert data["ok"] is True
    assert "model_loaded" in data
    assert data["prediction"] in (0, 1)


def test_predict_missing_field(client):
    payload = {"variance": 1.0, "skewness": 1.0}
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    data = r.get_json()
    assert data["ok"] is False
    assert "error" in data
    assert "Campo obrigatório ausente" in data["error"]


def test_predict_invalid_json_body(client):
    r = client.post(
        "/predict",
        data="não é json",
        content_type="application/json",
    )
    assert r.status_code == 400
    data = r.get_json()
    assert data["ok"] is False
    assert "JSON" in data["error"]


def test_predict_non_numeric_values(client):
    payload = {
        "variance": "abc",
        "skewness": 1.0,
        "curtosis": 1.0,
        "entropy": 1.0,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    data = r.get_json()
    assert data["ok"] is False
    assert "números válidos" in data["error"].lower()


def test_predict_json_array_not_object(client):
    r = client.post("/predict", json=[1, 2, 3])
    assert r.status_code == 400
    data = r.get_json()
    assert data["ok"] is False
    assert "objeto JSON" in data["error"]
