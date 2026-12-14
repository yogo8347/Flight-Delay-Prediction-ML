import pytest
from fastapi.testclient import TestClient

from flight_delay.api import create_app


@pytest.fixture()
def client(trained_dir):
    with TestClient(create_app(str(trained_dir))) as c:
        yield c


def test_health_model_options(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/model").json()["holdout_metrics"]["classification"]["roc_auc"] > 0
    o = client.get("/options").json()
    assert "C1" in o["carriers"] and "A03" in o["airports"]


def test_predict_single_and_batch_agree(client, query):
    one = client.post("/predict", json=query)
    assert one.status_code == 200
    batch = client.post("/predict/batch", json={"queries": [query, query]}).json()["results"]
    assert batch[0] == batch[1] == one.json()


@pytest.mark.parametrize("patch", [{"month": 13}, {"month": 0}, {"arr_flights": 0}, {"arr_flights": -5}, {"lag_rate": 1.5},
                                   {"lag_delay": -1}, {"carrier": ""}, {"extra": 1}, {"arr_flights": "many"}, {"month": 6.5}])
def test_bad_inputs_get_422(client, query, patch):
    assert client.post("/predict", json={**query, **patch}).status_code == 422


def test_unknown_airport_is_422_with_pointer_to_options(client, query):
    r = client.post("/predict", json={**query, "airport": "ZZZ"})
    assert r.status_code == 422 and "/options" in r.json()["detail"]


def test_one_bad_row_rejects_the_batch(client, query):
    assert client.post("/predict/batch", json={"queries": [query, {**query, "month": 99}]}).status_code == 422
    assert client.post("/predict/batch", json={"queries": []}).status_code == 422


def test_degraded_when_model_missing(tmp_path, query):
    with TestClient(create_app(str(tmp_path / "none"))) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json=query).status_code == 503
