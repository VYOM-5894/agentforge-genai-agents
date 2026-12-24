"""Lesson 3: LangGraph Planner -> Executor -> Critic workflow."""

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agent_forge.lesson1_structured import route_goal_structured
from agent_forge.tools import TOOL_REGISTRY


class AgentState(TypedDict):
    goal: str
    tool_name: str
    tool_arg: str
    observation: dict[str, Any]
    critique_passed: bool
    final_answer: str


def _planner_node(state: AgentState) -> dict[str, Any]:
    plan = route_goal_structured(state["goal"])
    return {"tool_name": plan.recommended_tool, "tool_arg": plan.tool_argument}


def _executor_node(state: AgentState) -> dict[str, Any]:
    fn = TOOL_REGISTRY.get(state["tool_name"])
    obs = fn(state["tool_arg"]) if fn is not None else {"note": "no_tool"}
    return {"observation": obs}


def _critic_node(state: AgentState) -> dict[str, Any]:
    obs = state["observation"]
    passed = bool(obs) and "error" not in obs
    answer = (
        f"[Critic Verified] Tool `{state['tool_name']}` returned: {obs}"
        if passed
        else "[Critic Flagged] Execution produced empty or error output."
    )
    return {"critique_passed": passed, "final_answer": answer}


def build_langgraph_workflow() -> Any:
    """Compile a 3-node LangGraph Planner -> Executor -> Critic state machine."""
    graph = StateGraph(AgentState)
    graph.add_node("planner", _planner_node)
    graph.add_node("executor", _executor_node)
    graph.add_node("critic", _critic_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "critic")
    graph.add_edge("critic", END)
    return graph.compile()


def run_graph_workflow(goal: str) -> dict[str, Any]:
    """Run the compiled LangGraph workflow on a user goal."""
    app = build_langgraph_workflow()
    result = app.invoke(
        {
            "goal": goal,
            "tool_name": "",
            "tool_arg": "",
            "observation": {},
            "critique_passed": False,
            "final_answer": "",
        }
    )
    return dict(result)
