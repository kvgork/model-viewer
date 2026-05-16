// model-viewer SPA — zero-build vanilla JS.
// Connects to the /live WebSocket and renders incoming Snapshot frames.

const $ = (id) => document.getElementById(id);

const wsUrl = (() => {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}/live`;
})();
$("ws-url").textContent = wsUrl;

const state = {
  ws: null,
  sessionId: null,
  activeLayer: null,
  recent: [],   // last N snapshots for timeline
  knownLayers: new Set(),
  totalDropped: 0,
};

const MAX_RECENT = 100;

function setBadge(id, text, klass) {
  const el = $(id);
  el.textContent = text;
  el.className = "badge";
  if (klass) el.classList.add(klass);
}

function connect() {
  const ws = new WebSocket(wsUrl);
  state.ws = ws;
  setBadge("connection-badge", "connecting…", "muted");

  ws.onopen = () => setBadge("connection-badge", "connected", "");
  ws.onclose = () => {
    setBadge("connection-badge", "disconnected", "err");
    setTimeout(connect, 1500); // auto-reconnect
  };
  ws.onerror = () => setBadge("connection-badge", "error", "err");
  ws.onmessage = (ev) => {
    let snap;
    try { snap = JSON.parse(ev.data); } catch (e) { return; }
    onSnapshot(snap);
  };
}

function onSnapshot(snap) {
  state.recent.push(snap);
  if (state.recent.length > MAX_RECENT) state.recent.shift();
  state.totalDropped += snap.dropped_since_last || 0;
  setBadge("dropped-badge", `dropped: ${state.totalDropped}`, state.totalDropped > 0 ? "muted" : "muted");

  $("session-pill").textContent = `session: ${snap.session_id.slice(0, 8)}…`;
  $("step-pill").textContent = `step: ${snap.step}`;
  $("phase-pill").textContent = `phase: ${snap.phase}`;

  if (state.sessionId !== snap.session_id) {
    state.sessionId = snap.session_id;
    state.knownLayers.clear();
    state.activeLayer = null;
  }

  // Refresh model tree if new layers appear.
  let treeChanged = false;
  for (const name of Object.keys(snap.tensors || {})) {
    if (!state.knownLayers.has(name)) {
      state.knownLayers.add(name);
      treeChanged = true;
    }
  }
  if (treeChanged) renderModelTree();

  // Auto-select first layer if none active.
  if (!state.activeLayer && state.knownLayers.size > 0) {
    state.activeLayer = [...state.knownLayers][0];
    renderModelTree();
  }

  renderLayerDetail(snap);
  renderScalars();
  renderIO(snap);
  renderTimeline();
}

function renderModelTree() {
  const ul = $("model-tree");
  ul.innerHTML = "";
  const layers = [...state.knownLayers].sort();
  if (layers.length === 0) {
    ul.innerHTML = '<li class="muted">waiting for first snapshot…</li>';
    return;
  }
  for (const name of layers) {
    const li = document.createElement("li");
    li.textContent = name;
    if (name === state.activeLayer) li.classList.add("active");
    li.onclick = () => {
      state.activeLayer = name;
      renderModelTree();
      const last = state.recent[state.recent.length - 1];
      if (last) renderLayerDetail(last);
    };
    ul.appendChild(li);
  }
}

function renderLayerDetail(snap) {
  const name = state.activeLayer;
  $("active-layer-name").textContent = name || "(none)";
  if (!name || !snap.tensors || !snap.tensors[name]) {
    Plotly.purge("histogram");
    Plotly.purge("attention");
    $("preview").innerHTML = '<p class="muted">No data for this layer in this snapshot.</p>';
    return;
  }
  const entry = snap.tensors[name];

  // Histogram
  if (entry.histogram) {
    const edges = entry.histogram.bin_edges;
    const counts = entry.histogram.counts;
    const xs = edges.slice(0, -1).map((e, i) => 0.5 * (e + edges[i + 1]));
    Plotly.react("histogram", [{
      x: xs, y: counts, type: "bar",
      marker: { color: "#4fb6f0" },
    }], {
      paper_bgcolor: "#14171c", plot_bgcolor: "#14171c",
      font: { color: "#e3e6eb", size: 10 },
      margin: { t: 16, b: 24, l: 32, r: 8 },
      title: { text: `histogram (μ=${entry.stats.mean.toFixed(3)}, σ=${entry.stats.std.toFixed(3)}, sparsity=${entry.stats.sparsity.toFixed(2)})`, font: { size: 11 } },
    }, { displayModeBar: false });
  } else {
    Plotly.purge("histogram");
  }

  // Preview (image / heatmap)
  const prev = entry.preview;
  if (prev && prev.data && (prev.format === "png_b64" || prev.format === "heatmap_b64")) {
    $("preview").innerHTML = `<img alt="${name} preview" src="data:image/png;base64,${prev.data}" /><div class="muted">shape: ${JSON.stringify(entry.shape)} dtype: ${entry.dtype}</div>`;
  } else {
    $("preview").innerHTML = `<div class="muted">shape: ${JSON.stringify(entry.shape)} dtype: ${entry.dtype} (no image preview this frame)</div>`;
  }

  // Attention (if there's an attention entry whose name shares a prefix)
  const attnKey = Object.keys(snap.attention || {}).find((k) => name.startsWith(k.split(".self_attn")[0]));
  if (attnKey) {
    const a = snap.attention[attnKey];
    $("attention").innerHTML = `<img alt="attention" style="max-width:100%" src="data:image/png;base64,${a.data}" /><div class="muted">attention ${attnKey}: heads=${a.heads} q=${a.q_len} k=${a.k_len}</div>`;
  } else {
    $("attention").innerHTML = "";
  }
}

function renderScalars() {
  if (state.recent.length === 0) return;
  const allKeys = new Set();
  for (const s of state.recent) for (const k of Object.keys(s.scalars || {})) allKeys.add(k);
  const traces = [];
  for (const k of [...allKeys].slice(0, 5)) {
    traces.push({
      x: state.recent.map((s) => s.step),
      y: state.recent.map((s) => s.scalars && k in s.scalars ? s.scalars[k] : null),
      name: k, mode: "lines", type: "scatter",
    });
  }
  Plotly.react("scalars", traces, {
    paper_bgcolor: "#14171c", plot_bgcolor: "#14171c",
    font: { color: "#e3e6eb", size: 10 },
    margin: { t: 8, b: 24, l: 32, r: 8 },
    legend: { x: 0, y: 1, font: { size: 9 } },
    showlegend: traces.length > 0,
  }, { displayModeBar: false });
}

function renderIO(snap) {
  $("io-input").innerHTML = `<h3>Input</h3>${renderIOEntries(snap.io_input || {})}`;
  $("io-output").innerHTML = `<h3>Output</h3>${renderIOEntries(snap.io_output || {})}`;
}

function renderIOEntries(d) {
  const keys = Object.keys(d);
  if (keys.length === 0) return '<p class="muted">—</p>';
  let html = '<table class="kv">';
  for (const k of keys) {
    const v = d[k];
    if (v.format === "png_b64" && v.data) {
      html += `<tr><td>${k}</td><td><img style="max-width:100%" src="data:image/png;base64,${v.data}" /></td></tr>`;
    } else if (v.values) {
      const sample = JSON.stringify(v.values).slice(0, 80);
      html += `<tr><td>${k}</td><td>${sample}</td></tr>`;
    } else if (v.shape) {
      html += `<tr><td>${k}</td><td>shape=${JSON.stringify(v.shape)} dtype=${v.dtype || ""}</td></tr>`;
    }
  }
  html += "</table>";
  return html;
}

function renderTimeline() {
  if (state.recent.length === 0) return;
  const xs = state.recent.map((s) => s.step);
  const lossY = state.recent.map((s) => s.scalars && "loss" in s.scalars ? s.scalars.loss : null);
  const droppedY = state.recent.map((s) => s.dropped_since_last || 0);
  Plotly.react("timeline", [
    { x: xs, y: lossY, name: "loss", mode: "lines+markers", type: "scatter", marker: { size: 4 } },
    { x: xs, y: droppedY, name: "dropped", mode: "lines", type: "scatter", yaxis: "y2", line: { color: "#f06f6f", dash: "dot" } },
  ], {
    paper_bgcolor: "#14171c", plot_bgcolor: "#14171c",
    font: { color: "#e3e6eb", size: 10 },
    margin: { t: 8, b: 20, l: 32, r: 32 },
    yaxis: { title: "" },
    yaxis2: { overlaying: "y", side: "right", showgrid: false, title: "" },
    legend: { x: 0, y: 1, font: { size: 9 } },
  }, { displayModeBar: false });
}

connect();
