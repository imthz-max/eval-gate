from uuid import uuid4
from fastapi.testclient import TestClient
from evalgate.api import create_app
from evalgate.core import Policy, decide, metrics, parse_label

def test_demo_blocks_and_persists_after_restart(tmp_path):
    db = tmp_path / "runs.sqlite3"
    with TestClient(create_app(db)) as client:
        assert client.get("/health").json()["dataset_cases"] == 30
        result = client.post("/runs", json={})
        assert result.status_code == 201
        r = result.json()
        assert r["mode"] == "demo"
        assert [x["case_id"] for x in r["baseline"]["cases"]] == [x["case_id"] for x in r["candidate"]["cases"]]
        assert r["gate"]["pass"] is False
        assert "accuracy_regression_exceeds_tolerance" in r["gate"]["reasons"]
        assert len(r["dataset_sha256"]) == 64 and len(r["prompt_sha256"]) == 64
    assert TestClient(create_app(db)).get("/runs/" + r["id"]).json() == r

def test_input_and_missing_run(tmp_path):
    client = TestClient(create_app(tmp_path / "r.sqlite3"))
    assert client.post("/runs", json={"min_accuracy": 2}).status_code == 422
    assert client.post("/runs", json={"model_path": "arbitrary"}).status_code == 422
    assert client.get(f"/runs/{uuid4()}").status_code == 404
    assert client.get("/runs/not-a-uuid").status_code == 422

def test_prediction_protocol():
    assert parse_label(" a. ") == "billing"
    assert parse_label("B") == "account"
    assert parse_label("C") == "delivery"
    assert parse_label("C because it's about shipping") is None
    assert parse_label("A/B") is None

def test_invalid_counts_as_miss():
    r = metrics([{"expected": "billing", "prediction": None, "latency_ms": 1},
                 {"expected": "account", "prediction": "account", "latency_ms": 9}])
    assert r["accuracy"] == 0.5 and r["invalid_outputs"] == 1
    assert r["p95_ms"] == 9

def test_policy_boundaries_and_latency():
    base = {"accuracy": .9}
    candidate = {"accuracy": .85, "p95_ms": 100}
    assert decide(base, candidate, Policy(.85, .05, 100))["pass"]
    assert decide(base, candidate, Policy(.86, .04, 99))["reasons"] == [
        "candidate_accuracy_below_floor", "accuracy_regression_exceeds_tolerance", "candidate_p95_exceeds_limit"]

def test_model_failure_is_not_pass(tmp_path):
    def fail(role):
        raise RuntimeError("test failure")
    app = create_app(tmp_path / "r.sqlite3", adapter_factory=fail)
    assert TestClient(app).post("/runs", json={}).status_code == 503
