"""Tests for the FastAPI surface, including validation and error codes."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings


@pytest.fixture
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_index_lists_the_endpoints(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "EcoMind AI"
    assert "/ask" in response.json()["endpoints"]


def test_health_reports_demo_mode(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mode"] == "demo"
    assert body["llm_model"] is None
    assert body["knowledge_base"]["documents"] == 5
    assert body["reports_stored"] == 0


def test_openapi_schema_is_served(client: TestClient):
    schema = client.get("/openapi.json").json()
    assert "/ask" in schema["paths"]
    assert "/reports" in schema["paths"]


def test_ask_returns_the_documented_payload(client: TestClient):
    response = client.post(
        "/ask",
        json={
            "question": "How can I reduce my electricity use at home?",
            "electricity_kwh": 300,
            "car_km": 450,
            "waste_kg": 30,
        },
    )
    assert response.status_code == 200

    body = response.json()
    assert set(body) == {
        "report_id",
        "created_at",
        "question",
        "answer",
        "mode",
        "model",
        "sources",
        "footprint",
        "recommendations",
        "trace",
        "latency_ms",
    }
    assert body["mode"] == "demo"
    assert body["answer"]
    assert body["sources"]
    assert body["footprint"]["total_kg"] == pytest.approx(238.8)
    assert body["footprint"]["electricity_kg"] == pytest.approx(135.0)
    assert body["footprint"]["transport_kg"] == pytest.approx(86.4)
    assert body["footprint"]["waste_co2e_kg"] == pytest.approx(17.4)
    assert body["footprint"]["highest_category"] == "Electricity"


def test_ask_defaults_missing_activity_to_zero(client: TestClient):
    response = client.post("/ask", json={"question": "How can I save water?"})
    assert response.status_code == 200
    assert response.json()["footprint"]["total_kg"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "How can I save energy?", "electricity_kwh": -1},
        {"question": "How can I save energy?", "car_km": -20},
        {"question": "How can I save energy?", "waste_kg": -0.5},
        {"question": "hi"},
        {"question": "   "},
        {"electricity_kwh": 10},
        {"question": "x" * 1001},
    ],
)
def test_invalid_payloads_are_rejected_with_422(client: TestClient, payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422
    assert "detail" in response.json()


def test_reports_lists_the_stored_report(client: TestClient):
    created = client.post(
        "/ask", json={"question": "What goes in the recycling bin?"}
    ).json()

    listed = client.get("/reports").json()
    assert listed["count"] == 1
    assert listed["reports"][0]["id"] == created["report_id"]
    assert listed["reports"][0]["mode"] == "demo"


def test_single_report_can_be_fetched(client: TestClient):
    created = client.post(
        "/ask", json={"question": "How can I cut my car fuel use?", "car_km": 400}
    ).json()

    response = client.get(f"/reports/{created['report_id']}")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == created["report_id"]
    assert body["answer"] == created["answer"]
    assert body["footprint"]["total_kg"] == created["footprint"]["total_kg"]


def test_unknown_report_returns_404(client: TestClient):
    assert client.get("/reports/not-a-real-id").status_code == 404


def test_reports_limit_is_validated(client: TestClient):
    assert client.get("/reports", params={"limit": 0}).status_code == 422
    assert client.get("/reports", params={"limit": 500}).status_code == 422
    assert client.get("/reports", params={"limit": 5}).status_code == 200


def test_no_report_is_stored_for_a_rejected_request(client: TestClient):
    client.post("/ask", json={"question": "How can I save energy?", "car_km": -5})
    assert client.get("/reports").json()["count"] == 0
