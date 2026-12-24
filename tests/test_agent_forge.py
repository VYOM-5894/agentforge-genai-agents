"""Tests for AgentForge: tools, memory, ReAct loop, LangGraph, multimodal & evals."""

import io

from fastapi.testclient import TestClient
from PIL import Image

from agent_forge.api import create_app
from agent_forge.evaluate import evaluate_agent_suite
from agent_forge.tools import safe_calculator


def test_safe_calculator_and_agent_eval_suite() -> None:
    assert safe_calculator("5000 / 250")["result"] == 20.0
    report = evaluate_agent_suite()
    assert report["tool_selection_accuracy"] == 1.0
    assert report["critic_pass_rate"] == 1.0


def test_agentforge_api_react_langgraph_and_multimodal() -> None:
    client = TestClient(create_app(db_path=":memory:"))
    assert client.get("/").status_code == 200
    assert client.get("/ready").json()["ready"] is True

    react_resp = client.post(
        "/run", json={"goal": "Analyze highest risk loan segment", "mode": "react"}
    )
    assert react_resp.status_code == 200
    assert react_resp.json()["result"]["steps_used"] == 1
    assert len(react_resp.json()["memory_recent"]) == 1

    lg_resp = client.post(
        "/run", json={"goal": "Calculate 125 * 8", "mode": "langgraph"}
    )
    assert lg_resp.status_code == 200
    assert lg_resp.json()["result"]["critique_passed"] is True

    img = Image.new("RGB", (32, 32), color=(120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    mm_resp = client.post(
        "/analyze-image", files={"file": ("test.png", buf.getvalue(), "image/png")}
    )
    assert mm_resp.status_code == 200
    assert mm_resp.json()["width"] == 32
