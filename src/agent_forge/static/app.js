const VIEW_META = {
  console: ["Agent Console", "Multi-step ReAct chaining, visual chart generation, LangGraph & SQLite memory"],
  multimodal: ["Multimodal Lab", "Inspect uploaded images and extract structured JSON insights"],
  evals: ["Agent Evals", "Automated tool-selection accuracy, schema compliance, and critic pass rate"],
  glossary: ["Glossary", "Plain-English reference for GenAI agent concepts"],
};

function switchTab(target) {
  const m = VIEW_META[target];
  if (!m) return;
  document.getElementById("view-title").textContent = m[0];
  document.getElementById("view-subtitle").textContent = m[1];
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
}

function renderTrace(data) {
  const box = document.getElementById("trace-cards");
  const steps = data.result.trace || [];
  if (steps.length > 0) {
    document.getElementById("steps-tag").textContent = `${steps.length} step(s)`;
    box.innerHTML = steps.map((s) => `
      <div class="code-block">
        <strong>Step ${s.step} · ${s.action}(${s.action_input})</strong>\n${s.thought}\nObs: ${JSON.stringify(s.observation)}
      </div>`).join("");
  } else {
    document.getElementById("steps-tag").textContent = "LangGraph";
    box.innerHTML = `<div class="code-block">Planner -> Executor (${data.result.tool_name}) -> Critic (passed=${data.result.critique_passed})</div>`;
  }
}

async function runAgent(goal, mode) {
  document.getElementById("mode-pill").textContent = `Mode: ${mode}`;
  const res = await fetch("/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ goal, mode }),
  });
  if (!res.ok) return;
  const data = await res.json();
  document.getElementById("agent-answer").textContent = data.result.final_answer;
  document.getElementById("lat-tag").textContent = data.result.latency_ms ? `${data.result.latency_ms} ms` : "graph";
  document.getElementById("plan-pre").textContent = JSON.stringify(data.structured_plan, null, 2);

  const chartEl = document.getElementById("chart-img");
  if (data.result.chart_image) {
    chartEl.src = data.result.chart_image;
    chartEl.hidden = false;
  } else {
    chartEl.hidden = true;
  }
  renderTrace(data);

  document.getElementById("mem-list").innerHTML = (data.memory_recent || [])
    .map((m) => `<div class="kv-row"><strong>${m.goal}</strong><p class="metric-label">${m.answer}</p></div>`).join("");
}

async function loadHealthAndEvals() {
  const [hRes, eRes] = await Promise.all([fetch("/health"), fetch("/eval-summary")]);
  if (hRes.ok) {
    document.getElementById("health-pill").classList.add("online");
    document.getElementById("health-text").textContent = "v3.0 Ready";
  }
  if (eRes.ok) {
    const e = await eRes.json();
    document.getElementById("ev-tool").textContent = `${(e.tool_selection_accuracy * 100).toFixed(0)}%`;
    document.getElementById("ev-schema").textContent = `${(e.schema_compliance_rate * 100).toFixed(0)}%`;
    document.getElementById("ev-critic").textContent = `${(e.critic_pass_rate * 100).toFixed(0)}%`;
    document.getElementById("ev-steps").textContent = e.avg_steps;
    document.getElementById("ev-pre").textContent = JSON.stringify(e.details, null, 2);
  }
}

document.querySelectorAll(".nav-tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
  const map = { 1: "console", 2: "multimodal", 3: "evals", 4: "glossary" };
  if (map[e.key]) switchTab(map[e.key]);
});
document.querySelectorAll(".preset-btn[data-g]").forEach((b) => b.addEventListener("click", () => {
  document.getElementById("goal-input").value = b.dataset.g;
  runAgent(b.dataset.g, document.getElementById("mode-select").value);
}));
document.getElementById("agent-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runAgent(document.getElementById("goal-input").value, document.getElementById("mode-select").value);
});
document.getElementById("clear-mem-btn").addEventListener("click", async () => {
  await fetch("/memory/clear", { method: "POST" });
  document.getElementById("mem-list").innerHTML = "";
});
document.getElementById("mm-file").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/analyze-image", { method: "POST", body: fd });
  document.getElementById("mm-pre").textContent = JSON.stringify(await res.json(), null, 2);
});

document.getElementById("goal-input").value = "Plot portfolio risk chart and calculate 5000 / 250";
loadHealthAndEvals();
runAgent(document.getElementById("goal-input").value, "react");
