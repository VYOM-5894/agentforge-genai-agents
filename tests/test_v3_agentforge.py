"""Tests for AgentForge v3.0 multi-step chaining, chart generation, and memory clear."""

from fastapi.testclient import TestClient

from agent_forge.api import create_app


def test_v3_multistep_chart_and_memory_clear() -> None:
    client = TestClient(create_app(db_path=":memory:"))
    assert "3.0" in client.get("/").text
    assert client.get("/health").json()["version"] == "3.0.0"

    resp = client.post(
        "/run",
        json={"goal": "Plot portfolio risk chart and calculate 5000 / 250", "mode": "react"},
    )
    assert resp.status_code == 200
    res = resp.json()["result"]
    assert res["steps_used"] == 2
    assert res["chart_image"].startswith("data:image/png;base64,")

    clr = client.post("/memory/clear")
    assert clr.status_code == 200
    assert clr.json()["episodes"] == 0
