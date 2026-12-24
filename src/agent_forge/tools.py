"""Sandboxed tool registry for AgentForge (AST math, Pandas analytics, KB lookup)."""

import ast
import base64
import io
import operator
from collections.abc import Callable
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

SAMPLE_PORTFOLIO = pd.DataFrame(
    [
        {"segment": "prime", "loans": 120, "avg_credit": 765, "default_rate": 0.04},
        {"segment": "near_prime", "loans": 85, "avg_credit": 655, "default_rate": 0.14},
        {"segment": "subprime", "loans": 45, "avg_credit": 555, "default_rate": 0.34},
    ]
)

KB_ENTRIES: dict[str, str] = {
    "finshield": "FinShield uses an optimal 10% calibrated probability cutoff (FN=$5000, FP=$250).",
    "visionguard": "VisionGuard runs MobileNetV3-Small on CPU via ONNX FP32/INT8 + Grad-CAM.",
    "documind": "DocuMind combines BM25 + FAISS using Reciprocal Rank Fusion (RRF).",
    "agentforge": "AgentForge runs a ReAct loop and LangGraph Planner->Executor->Critic workflow.",
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return float(_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return float(_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right)))
    raise ValueError("Unsupported math expression")


def safe_calculator(expression: str) -> dict[str, Any]:
    """Evaluate a pure arithmetic expression safely using Python's AST."""
    tree = ast.parse(expression.strip(), mode="eval")
    result = round(_eval_ast(tree.body), 4)
    return {"expression": expression, "result": result}


def analyze_portfolio(metric: str = "summary") -> dict[str, Any]:
    """Run Pandas aggregation over the sample loan portfolio."""
    if metric == "highest_risk":
        row = SAMPLE_PORTFOLIO.sort_values("default_rate", ascending=False).iloc[0]
        return row.to_dict()
    total_loans = int(SAMPLE_PORTFOLIO["loans"].sum())
    weighted_default = float(
        (SAMPLE_PORTFOLIO["loans"] * SAMPLE_PORTFOLIO["default_rate"]).sum() / total_loans
    )
    return {
        "total_loans": total_loans,
        "weighted_default_rate": round(weighted_default, 4),
        "segments": SAMPLE_PORTFOLIO.to_dict(orient="records"),
    }


def lookup_kb(topic: str) -> dict[str, Any]:
    """Search the AgentForge technical knowledge base."""
    q = topic.lower()
    hits = {k: v for k, v in KB_ENTRIES.items() if k in q or q in v.lower()}
    if not hits:
        return {"matches": KB_ENTRIES}
    return {"matches": hits}


def plot_portfolio_chart(_arg: str = "") -> dict[str, Any]:
    """Generate a minimalist dark bar chart of portfolio segment default rates."""
    fig, ax = plt.subplots(figsize=(5.2, 2.8), dpi=120)
    fig.patch.set_facecolor("#0e0e13")
    ax.set_facecolor("#070709")
    bars = ax.bar(
        SAMPLE_PORTFOLIO["segment"],
        SAMPLE_PORTFOLIO["default_rate"] * 100.0,
        color=["#22c55e", "#f59e0b", "#ef4444"],
    )
    ax.set_ylabel("Default Rate (%)", color="#f4f4f6", fontsize=9)
    ax.set_title("Portfolio Default Risk by Segment", color="#f4f4f6", fontsize=10)
    ax.tick_params(colors="#8a8a98", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#202029")
    for bar, val in zip(bars, SAMPLE_PORTFOLIO["default_rate"] * 100.0, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.8,
            f"{val:.0f}%",
            ha="center",
            color="#f4f4f6",
            fontsize=8,
        )
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "chart_title": "Portfolio Default Risk by Segment",
        "chart_image": f"data:image/png;base64,{encoded}",
    }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "safe_calculator": safe_calculator,
    "analyze_portfolio": analyze_portfolio,
    "lookup_kb": lookup_kb,
    "plot_portfolio_chart": plot_portfolio_chart,
}
