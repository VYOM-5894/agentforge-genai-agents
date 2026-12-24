"""Lesson 2/3: Multi-step ReAct (Thought -> Action -> Observation) agent loop."""

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from agent_forge.lesson1_structured import route_goal_structured
from agent_forge.memory import EpisodicMemory
from agent_forge.tools import TOOL_REGISTRY


@dataclass(frozen=True)
class ReActStep:
    step: int
    thought: str
    action: str
    action_input: str
    observation: dict[str, Any]


def _split_subgoals(goal: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\s+(?:and then|and|then)\s+|;\s*", goal, flags=re.I)]
    return [p for p in parts if p] or [goal]


def run_react_agent(
    goal: str,
    memory: EpisodicMemory | None = None,
    max_steps: int = 4,
) -> dict[str, Any]:
    """Execute a budgeted multi-step ReAct loop with episodic memory & visual chart support."""
    t0 = time.perf_counter()
    trace: list[ReActStep] = []
    subgoals = _split_subgoals(goal)[:max_steps]
    primary_intent = "general"
    chart_image: str | None = None
    summaries: list[str] = []

    for idx, subgoal in enumerate(subgoals, start=1):
        plan = route_goal_structured(subgoal)
        if idx == 1:
            primary_intent = plan.intent
        tool_fn = TOOL_REGISTRY.get(plan.recommended_tool)
        if tool_fn is None:
            continue
        obs = tool_fn(plan.tool_argument)
        display_obs = dict(obs)
        if "chart_image" in display_obs:
            chart_image = str(display_obs.pop("chart_image"))
            display_obs["chart_ready"] = True
        trace.append(
            ReActStep(
                step=idx,
                thought=f"Subgoal '{subgoal}' -> '{plan.intent}' via '{plan.recommended_tool}'.",
                action=plan.recommended_tool,
                action_input=plan.tool_argument,
                observation=display_obs,
            )
        )
        summaries.append(f"{plan.recommended_tool}: {json.dumps(display_obs)}")

    final_answer = (
        " | ".join(summaries)
        if summaries
        else f"Answered directly without external tools for goal: {goal}"
    )

    if memory is not None:
        memory.save(goal=goal, answer=final_answer, steps_used=len(trace))

    return {
        "goal": goal,
        "intent": primary_intent,
        "final_answer": final_answer,
        "steps_used": len(trace),
        "chart_image": chart_image,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "trace": [
            {
                "step": s.step,
                "thought": s.thought,
                "action": s.action,
                "action_input": s.action_input,
                "observation": s.observation,
            }
            for s in trace
        ],
    }
