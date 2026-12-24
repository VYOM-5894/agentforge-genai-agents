# AgentForge v3.0 — Autonomous Multi-Step Tool-Using AI Agent

> **GenAI Agent engineering platform** featuring Pydantic structured routing, sandboxed Python tools (AST math, Pandas analytics, KB lookup, Matplotlib charts), a multi-step ReAct loop, a `LangGraph` Planner→Executor→Critic workflow, SQLite episodic memory, and automated agent evals.

---

## Screenshot

![AgentForge Multi-Step Agent Console](docs/images/agent_console.png)

---

## Why Use AgentForge? (Benefits & Real-World Use)
- **AI That Executes Real Work**: Instead of guessing math or fabricating numbers, AgentForge routes tasks to deterministic tools—calculating exact arithmetic safely via AST, querying Pandas dataframes, and generating PNG charts.
- **Reliable Structured Outputs**: Enforces strict `Pydantic` schemas (`StructuredTaskPlan`, `MultimodalImageReport`) so downstream systems never break on malformed text.
- **Multi-Step Reasoning & Verification**: Chains compound goals across multiple tools in a **ReAct** loop or validates outputs with a **LangGraph Critic** node, while remembering past runs in SQLite.
- **Multimodal Image Inspection**: Upload any chart or image to extract structured visual metrics and summaries.

## How It Works
1. **Structured Intent Routing (`lesson1_structured.py`)**: Parses user goals (via Gemini structured JSON schema if `GEMINI_API_KEY` is set, or deterministic router) into a validated `StructuredTaskPlan`.
2. **Sandboxed Tools & Multi-Step Orchestration (`tools.py`, `react_agent.py`, `graph_agent.py`)**: Splits compound goals (e.g., `"Plot portfolio risk chart and calculate 5000 / 250"`), executes `safe_calculator`, `analyze_portfolio`, `lookup_kb`, or `plot_portfolio_chart` step-by-step in **ReAct** or a **LangGraph** `Planner → Executor → Critic` graph.
3. **Episodic Memory & Evals (`memory.py`, `evaluate.py`, `api.py`)**: Persists past runs in SQLite, supports multimodal image inspection (`/analyze-image`), and tracks tool-selection accuracy and critic pass rates.

## Tech Stack
`Python 3.12` · `uv` · `LangGraph` · `Pydantic` · `Google GenAI` · `Pandas` · `Matplotlib` · `Pillow` · `SQLite` · `FastAPI` · `Docker`

---

## Local PC Startup Guide

### Prerequisites
- Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/).
- *(Optional)* Add a free Gemini API key in `.env` for live Gemini structured routing & vision summaries (works fully offline with deterministic tools when `.env` is omitted).

### 1. Clone & Install
```bash
git clone https://github.com/VYOM-5894/agentforge-genai-agents.git
cd agentforge-genai-agents
uv sync
```

### 2. Optional: Configure `.env`
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
```

### 3. Launch the Web App
```bash
uv run uvicorn agent_forge.api:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser to run single or chained goals, switch between ReAct and LangGraph, test Multimodal image analysis, and view Agent Evals.

### 4. Run Automated Evals & Tests
```bash
uv run python -m agent_forge.evaluate
uv run ruff check src tests && uv run pytest -v
```

### Docker Option
```bash
docker build -t agentforge-api:v3 .
docker run --rm -p 8000:8000 agentforge-api:v3
```
