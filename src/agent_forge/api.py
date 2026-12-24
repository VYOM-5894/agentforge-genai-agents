"""AgentForge FastAPI service: ReAct + LangGraph agent, multimodal analysis, memory & evals."""

import io
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from agent_forge.evaluate import evaluate_agent_suite
from agent_forge.graph_agent import run_graph_workflow
from agent_forge.lesson1_structured import analyze_image_structured, route_goal_structured
from agent_forge.memory import EpisodicMemory
from agent_forge.react_agent import run_react_agent

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RunAgentRequest(BaseModel):
    goal: str = Field(..., min_length=1, max_length=600)
    mode: str = Field(default="react")


def create_app(db_path: str | Path = ":memory:") -> FastAPI:
    load_dotenv()
    app = FastAPI(title="AgentForge GenAI Suite", version="3.0.0")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    memory = EpisodicMemory(db_path=db_path)
    stats = {"runs": 0}

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": "3.0.0", "episodes": len(memory.recent(limit=50))}

    @app.post("/memory/clear")
    def clear_memory() -> dict[str, Any]:
        memory.clear()
        return {"cleared": True, "episodes": 0}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        return {"ready": True, "episodes": len(memory.recent(limit=50))}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return f"agentforge_runs_total {stats['runs']}\n"

    @app.post("/run")
    def run_agent(payload: RunAgentRequest) -> dict[str, Any]:
        stats["runs"] += 1
        structured = route_goal_structured(payload.goal).model_dump()
        if payload.mode == "langgraph":
            graph_out = run_graph_workflow(payload.goal)
            memory.save(payload.goal, graph_out["final_answer"], 3)
            return {
                "mode": "langgraph",
                "structured_plan": structured,
                "result": graph_out,
                "memory_recent": memory.recent(limit=5),
            }

        react_out = run_react_agent(payload.goal, memory=memory)
        return {
            "mode": "react",
            "structured_plan": structured,
            "result": react_out,
            "memory_recent": memory.recent(limit=5),
        }

    @app.post("/analyze-image")
    async def analyze_image(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        try:
            img = Image.open(io.BytesIO(raw))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc
        return analyze_image_structured(img).model_dump()

    @app.get("/eval-summary")
    def eval_summary() -> dict[str, Any]:
        return evaluate_agent_suite()

    return app


app = create_app()
