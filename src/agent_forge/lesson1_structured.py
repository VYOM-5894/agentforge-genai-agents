"""Lesson 1: Strict Pydantic structured outputs & multimodal image inspection."""

import os
import re
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field


class StructuredTaskPlan(BaseModel):
    """Strict JSON schema extracted from natural-language user goals."""

    intent: Literal["calculation", "portfolio_analytics", "knowledge_lookup", "chart", "general"]
    recommended_tool: Literal[
        "safe_calculator", "analyze_portfolio", "lookup_kb", "plot_portfolio_chart", "none"
    ]
    tool_argument: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class MultimodalImageReport(BaseModel):
    """Structured analysis produced from an uploaded image."""

    width: int
    height: int
    mode: str
    mean_brightness: float
    contrast_std: float
    summary: str
    provider: str


def route_goal_structured(goal: str) -> StructuredTaskPlan:
    """Route a user goal into a validated Pydantic action plan (Gemini or deterministic)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"Classify this goal and pick one tool: {goal}",
                config={
                    "response_mime_type": "application/json",
                    "response_schema": StructuredTaskPlan,
                },
            )
            if resp.text:
                return StructuredTaskPlan.model_validate_json(resp.text)
        except Exception:
            pass

    lower = goal.lower()
    math_pattern = r"(\d+(?:\.\d+)?\s*[\+\-\*/]\s*\d+(?:\.\d+)?(?:\s*[\+\-\*/]\s*\d+(?:\.\d+)?)*)"
    math_match = re.search(math_pattern, goal)
    if math_match or any(w in lower for w in ("calculate", "compute", "multiply", "divide")):
        expr = math_match.group(1) if math_match else "5000 / 250"
        return StructuredTaskPlan(
            intent="calculation",
            recommended_tool="safe_calculator",
            tool_argument=expr,
            confidence=0.95,
        )
    if any(w in lower for w in ("chart", "plot", "graph", "visual")):
        return StructuredTaskPlan(
            intent="chart",
            recommended_tool="plot_portfolio_chart",
            tool_argument="default_rate",
            confidence=0.94,
        )
    if any(w in lower for w in ("portfolio", "loan", "segment", "default", "risk")):
        arg = "highest_risk" if "highest" in lower else "summary"
        return StructuredTaskPlan(
            intent="portfolio_analytics",
            recommended_tool="analyze_portfolio",
            tool_argument=arg,
            confidence=0.92,
        )
    if any(w in lower for w in ("finshield", "visionguard", "documind", "onnx", "rrf", "cutoff")):
        return StructuredTaskPlan(
            intent="knowledge_lookup",
            recommended_tool="lookup_kb",
            tool_argument=goal,
            confidence=0.90,
        )
    return StructuredTaskPlan(
        intent="general",
        recommended_tool="lookup_kb",
        tool_argument="agentforge",
        confidence=0.75,
    )


def analyze_image_structured(img: Image.Image) -> MultimodalImageReport:
    """Inspect image metrics and produce a structured multimodal report."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    brightness = round(float(arr.mean()), 2)
    contrast = round(float(arr.std()), 2)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    summary = (
        f"Image is {rgb.width}x{rgb.height} ({img.mode}) with mean brightness "
        f"{brightness}/255 and contrast std {contrast}."
    )
    provider = "deterministic-vision"
    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=["Summarize this image concisely in 1 sentence.", rgb],
            )
            if resp.text:
                summary = resp.text.strip()
                provider = "gemini-multimodal"
        except Exception:
            pass

    return MultimodalImageReport(
        width=rgb.width,
        height=rgb.height,
        mode=img.mode,
        mean_brightness=brightness,
        contrast_std=contrast,
        summary=summary,
        provider=provider,
    )
