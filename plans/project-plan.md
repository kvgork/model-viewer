# model-viewer — Project Plan (Phase 2 — Architecture)

**Date:** 2026-05-16
**Author:** master-project-orchestrator (Opus)
**Input:** `plans/research-findings.md` (Phase 1)
**Output target:** v1 ship — pixi package + core hooks + web UI shell + post-hoc mode end-to-end + replay mode + SmolVLA stub connector.

---

## 1. System diagram

```
                       ┌─────────────────────────────────────────────┐
                       │              user code (any)                │
                       │   model = torch.nn.Module instance          │
                       └──────────────────┬──────────────────────────┘
                                          │  with attach(model) as insp:
                                          ▼
┌──────────────────────────────────────────────────────────────────────┐
│                          model_viewer.core                           │
│  ┌───────────┐   ┌──────────────┐   ┌──────────────┐  ┌────────────┐ │
│  │ Inspector │──▶│ HookManager  │──▶│ Summarizer   │─▶│ SinkRouter │ │
│  └───────────┘   └──────────────┘   └──────────────┘  └─────┬──────┘ │
│        ▲                                                    │        │
│        │ watch_paths                                        │        │
│  ┌─────┴──────────────────────────────────────────────┐     │        │
│  │     model_viewer.connectors (optional extras)      │     │        │
│  │  smolvla  │  leworldmodel  │  generic_transformer  │     │        │
│  └────────────────────────────────────────────────────┘     │        │
└─────────────────────────────────────────────────────────────┼────────┘
                                                              │
                  ┌───────────────────────────────────────────┼───────┐
                  ▼                                           ▼       ▼
         ┌────────────────────┐                  ┌────────────────────────┐
         │  WebSocketSink     │                  │  ZarrSink (persistence)│
         │  ws://localhost/   │                  │  + NDJsonSink (mirror) │
         └─────────┬──────────┘                  └────────────────────────┘
                   │
                   ▼
       ┌──────────────────────────┐
       │   FastAPI server (uvi)   │
       │  /live (WS)  /tensor/*   │
       │  /static (Vue dist)      │
       └─────────────┬────────────┘
                     │
                     ▼
              ┌──────────────┐
              │ Vue 3 SPA    │
              │ model tree   │
              │ timeline     │
              │ layer panel  │
              │ scalars + IO │
              └──────────────┘
```

## 2. Package layout

```
model-viewer/
├─ pixi.toml                       # workspace + features + tasks
├─ pyproject.toml                  # build backend = hatchling; deps from pixi
├─ README.md
├─ CLAUDE.md                       # session orientation (mirrors training repo style)
├─ ARCHITECTURE.md                 # this plan, distilled
├─ USAGE.md                        # how to run each observe mode
├─ src/
│  └─ model_viewer/
│     ├─ __init__.py               # exports: attach, Inspector, __version__
│     ├─ _version.py               # single source of version
│     ├─ core/
│     │  ├─ __init__.py
│     │  ├─ inspector.py           # Inspector context manager (public API)
│     │  ├─ hooks.py               # HookManager — register/remove forward+backward hooks
│     │  ├─ summarize.py           # tensor → Snapshot summary
│     │  ├─ snapshot.py            # pydantic schema for the wire payload
│     │  ├─ paths.py               # WatchPath resolution + validation
│     │  └─ session.py             # Session id + clock + step counter
│     ├─ sinks/
│     │  ├─ __init__.py
│     │  ├─ base.py                # Sink protocol
│     │  ├─ websocket.py           # WebSocketSink (producer side, asyncio.Queue)
│     │  ├─ ndjson.py              # NDJsonSink (line-delimited JSON to file)
│     │  └─ zarr.py                # ZarrSink (full tensor archive, opt-in)
│     ├─ server/
│     │  ├─ __init__.py
│     │  ├─ app.py                 # FastAPI app factory
│     │  ├─ live.py                # WebSocket /live endpoint
│     │  ├─ tensor.py              # GET /tensor/{session}/{step}/{layer} (safetensors)
│     │  ├─ replay.py              # POST /replay {ndjson_path} → replays into /live
│     │  └─ posthoc.py             # POST /posthoc {ckpt_path,sample} → one-shot
│     ├─ persistence/
│     │  ├─ __init__.py
│     │  ├─ zarr_store.py          # open/close/append to Zarr v3 archive
│     │  └─ ndjson_replay.py       # read .ndjson and emit timed events
│     ├─ connectors/
│     │  ├─ __init__.py
│     │  ├─ generic.py             # auto-detect transformer attention via duck-typing
│     │  └─ lerobot/
│     │     ├─ __init__.py
│     │     ├─ smolvla.py          # SmolVLA paths + attach helper
│     │     ├─ leworldmodel.py     # LeWM paths + attach helper
│     │     └─ checkpoint.py       # load_checkpoint(path) → torch.nn.Module
│     ├─ cli.py                    # `model-viewer` console entry (serve|posthoc|replay|version)
│     ├─ web/                      # built Vue SPA (git-ignored source, built artifacts checked in for v1)
│     │  └─ static/
│     │     ├─ index.html
│     │     ├─ assets/*.js
│     │     └─ assets/*.css
│     └─ logging.py                # tiny structured logger
├─ web-src/                        # Vue source (vite project) — separate so it doesn't pollute wheel
│  ├─ package.json
│  ├─ vite.config.ts
│  ├─ tsconfig.json
│  ├─ index.html
│  └─ src/
│     ├─ main.ts
│     ├─ App.vue
│     ├─ stores/
│     │  ├─ session.ts             # WS connection + snapshot history
│     │  └─ selection.ts           # which layer is focused
│     ├─ components/
│     │  ├─ ModelTree.vue          # left pane — module hierarchy
│     │  ├─ Timeline.vue           # scrubbable step timeline
│     │  ├─ LayerPanel.vue         # histogram + image preview + attention
│     │  ├─ ScalarsPanel.vue       # loss/lr/grad
│     │  └─ IOPanel.vue            # input frames + output action
│     ├─ wire/
│     │  ├─ snapshot.ts            # TS types matching core.snapshot.py
│     │  └─ ws.ts                  # WS client with reconnect + dropped-frame counter
│     └─ ui/
│        ├─ histogram.ts           # Plotly histogram builder
│        ├─ heatmap.ts             # Plotly heatmap builder
│        └─ actiondist.ts          # action histogram builder
├─ tests/
│  ├─ conftest.py
│  ├─ test_core_hooks.py
│  ├─ test_core_summarize.py
│  ├─ test_core_snapshot_schema.py
│  ├─ test_sinks_websocket.py
│  ├─ test_sinks_ndjson.py
│  ├─ test_sinks_zarr.py
│  ├─ test_server_app.py           # FastAPI TestClient
│  ├─ test_server_live.py          # WS handshake + one snapshot round-trip
│  ├─ test_server_tensor.py        # safetensors download
│  ├─ test_server_replay.py
│  ├─ test_server_posthoc.py
│  ├─ test_persistence_zarr.py
│  ├─ test_persistence_ndjson_replay.py
│  ├─ test_connectors_generic.py
│  ├─ test_connectors_lerobot_smolvla.py   # mocked SmolVLA structure; no real lerobot import
│  └─ test_cli.py
├─ examples/
│  ├─ posthoc_dummy.py             # toy CNN → ckpt → model-viewer posthoc
│  ├─ live_inference_dummy.py      # toy model in a loop, push to WS
│  └─ smolvla_attach_sketch.py     # comment-only sketch of the lerobot integration
└─ plans/
   ├─ research-findings.md
   ├─ project-plan.md
   └─ implementation-plan.md
```

## 3. Public API surface (v1 contract)

```python
# model_viewer/__init__.py
from .core.inspector import Inspector, attach
from ._version import __version__

# Usage A — context manager for in-process attach
import model_viewer as mv

with mv.attach(model,
               watch=["*.encoder.layer.*.self_attn",
                      "*.action_head"],
               sink="ws://localhost:8765/ingest") as insp:
    for batch in loader:
        out = model(batch)
        loss = compute_loss(out, batch)
        insp.step(loss=loss.item(), lr=optim.param_groups[0]["lr"])

# Usage B — manual control
inspector = mv.Inspector(model, watch=[...])
inspector.attach(sink=mv.NDJsonSink("run.ndjson"))
...
inspector.detach()
```

### CLI

```
$ model-viewer serve [--host HOST] [--port PORT] [--archive-dir DIR] [--dry-run]
$ model-viewer posthoc --checkpoint PATH --connector smolvla [--input-sample PATH]
$ model-viewer replay --ndjson PATH [--speed FLOAT]
$ model-viewer version
```

All accept `--dry-run` and exit 0 after printing the resolved plan (mirrors the training-repo dry-run discipline).

### Wire schema (pydantic v2)

The `Snapshot` model from `core/snapshot.py` is the single source of truth. It is serialized to JSON for the WS channel and to `.ndjson` for persistence. The TS-side `web-src/src/wire/snapshot.ts` is generated from it via `datamodel-code-generator` in CI (v1: hand-mirrored, with a parity test that asserts the JSON Schema matches the TS interface field names).

### Sink protocol

```python
class Sink(Protocol):
    async def write(self, snapshot: Snapshot) -> None: ...
    async def close(self) -> None: ...
```

`SinkRouter` fan-outs to one or more sinks. Sinks must be non-blocking and drop on backpressure.

## 4. Wire protocol — exact field semantics

(Authoritative reference; the schema in `core/snapshot.py` mirrors this.)

| Field | Type | Required | Meaning |
|---|---|---|---|
| `session_id` | str | yes | UUID-like; ties together a producer session |
| `step` | int | yes | Monotonic per session |
| `wall_time_ms` | int | yes | epoch ms at capture |
| `phase` | enum | yes | `train` \| `infer` \| `posthoc` \| `replay` |
| `tensors[name]` | object | no | per watched activation: `shape`, `dtype`, `device`, `stats`, `histogram`, `preview` |
| `attention[name]` | object | no | per attention layer: `heads`, `q_len`, `k_len`, `format`, `data` |
| `io.input[key]` | object | no | per input modality: `format` + `data` |
| `io.output[key]` | object | no | output dict, shape + downsampled values |
| `grads[name]` | object | no | per parameter (or grouped): `norm`, `max`, `nans` |
| `scalars[key]` | float | no | loss, lr, step_time_ms, anything else |
| `dropped_since_last` | int | no | producer-side dropped-frame counter |

`tensors[name].preview.format ∈ {"png_b64", "heatmap_b64", "scatter_xy", null}`. Empty preview means "only stats this frame" (used in 1-of-K sampling).

## 5. Persistence format

- **`<archive_dir>/<session_id>.ndjson`** — one Snapshot per line, gzipped on close.
- **`<archive_dir>/<session_id>.zarr/`** — opt-in Zarr v3 store created when `Inspector(archive=True)`. Layout:
  ```
  <session_id>.zarr/
   ├─ meta.json                  # session metadata, schema version
   ├─ <layer-name>/
   │   ├─ activation/            # (step, *original-shape) chunked along step axis
   │   ├─ grad/                  # same as above; only present if backward hooks active
   │   └─ stats.parquet          # per-step stats summary, cheap to scan
   └─ scalars.parquet            # all scalar metrics
  ```
- The Zarr archive is what the `GET /tensor/{session}/{step}/{layer}` endpoint reads from. If Zarr archive is off, the endpoint returns `404`.

## 6. Loose-coupling rules

1. `model_viewer.core.*` and `model_viewer.server.*` and `model_viewer.persistence.*` MUST NOT import `lerobot`, `transformers`, or any HF library.
2. `model_viewer.connectors.lerobot.*` MAY import lerobot, but ONLY inside function bodies (lazy). Top-level imports limited to `typing`, `pathlib`, `dataclasses`.
3. CI smoke test: `python -c "import model_viewer; import model_viewer.core; import model_viewer.server"` must succeed in the `default` pixi env (no lerobot installed).
4. CI smoke test for connector: `python -c "import model_viewer.connectors.lerobot.smolvla"` must succeed in `default` env; the actual `attach` helper raises `ConnectorUnavailable` with install hint if lerobot is missing.

## 7. Pixi configuration sketch

```toml
[workspace]
name = "model-viewer"
version = "0.1.0"
channels = ["conda-forge"]
platforms = ["linux-64"]

[dependencies]
python = ">=3.10,<3.13"
pip = "*"
nodejs = ">=20"

[pypi-dependencies]
model-viewer = { path = ".", editable = true }
fastapi = ">=0.110"
uvicorn = { version = ">=0.27", extras = ["standard"] }
pydantic = ">=2.6"
zarr = ">=3.0"
safetensors = ">=0.4"
numpy = ">=1.24"
pillow = ">=10"

[feature.dev.dependencies]
pytest = "*"
ruff = "*"
hatchling = "*"
[feature.dev.pypi-dependencies]
pytest-asyncio = "*"
httpx = "*"           # FastAPI TestClient WS support
websockets = "*"
torch = ">=2.1"       # for tests; not a runtime hard dep

[feature.lerobot.pypi-dependencies]
lerobot = { version = "==0.5.1", extras = ["smolvla"] }   # pin matches deploy package
torch = ">=2.1"

[environments]
default = ["dev"]                    # core + tests, no lerobot
full = ["dev", "lerobot"]            # everything

[tasks]
test = "pytest -q tests/"
lint = "ruff check src/ tests/"
fmt = "ruff format src/ tests/"
build-web = "bash scripts/build_web.sh"   # vite build → src/model_viewer/web/static/
dev-web = "bash scripts/dev_web.sh"       # vite dev server (5173) + uvicorn (8000) concurrent
serve = "model-viewer serve"
posthoc = "model-viewer posthoc"
replay = "model-viewer replay"
build = "python -m hatchling build"
```

`torch` is intentionally listed only in `feature.dev` and `feature.lerobot`. Core production install does NOT pull torch — meaning `pip install model-viewer` works for someone who only wants to consume the UI + replay engine (e.g. a teammate inspecting a `.ndjson` from disk).

## 8. Phasing (build order)

Phases run sequentially per the user's instruction "commit per task"; within each phase, tasks marked `[P]` may execute in parallel.

| Phase | Name | Deliverable | Acceptance |
|---|---|---|---|
| P0 | Skeleton | pixi.toml, pyproject, README, src layout, empty modules, hello-test | `pixi install && pixi run test` green; `python -c "import model_viewer"` works |
| P1 | Core hooks | Inspector, HookManager, Summarizer, Snapshot schema, paths.py, session.py | Hook attach to a toy CNN, get one Snapshot. ≥ 95% unit-test coverage on core/ |
| P2 | Sinks + persistence | WebSocketSink (client side), NDJsonSink, ZarrSink, ndjson_replay | `Inspector(sinks=[NDJsonSink])` writes a parseable file; replay yields same Snapshots |
| P3 | Server (FastAPI) | app.py, /live WS, /tensor route, /posthoc, /replay, /version | TestClient hits all routes; round-trip a Snapshot through /live in < 50 ms |
| P4 | Web UI shell | Vue 3 + Vite scaffold, App.vue + 5 components, wire/ws.ts, stores | `pixi run dev-web` serves the SPA; connects to /live; shows snapshots |
| P5 | Post-hoc mode end-to-end | `model-viewer posthoc --checkpoint dummy.pt` runs a dummy model, captures snapshots, serves them, browser renders | `examples/posthoc_dummy.py` produces a viewable session |
| P6 | Replay mode end-to-end | `model-viewer replay --ndjson run.ndjson` re-streams a recorded session | Run P5, save ndjson, replay it, identical UI |
| P7 | SmolVLA stub connector | `model_viewer.connectors.lerobot.smolvla` with watch-path constants, `attach(policy)` helper, fake-SmolVLA test fixture | Test against a hand-built `nn.Module` that mirrors SmolVLA attribute paths |
| P8 | Docs + final polish | README, USAGE.md, ARCHITECTURE.md, examples/ | All three runnable from a fresh `pixi install` |

**v2 (NOT in this build, listed for context):** lerobot-train wrapper script; live-inference connector against robot-data-runner; LeWM connector; Captum/TransformerLens probes; multi-GPU; W&B/TensorBoard sink bridges.

## 9. Risks and mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Vue build adds friction for a Python-shop team | Medium | Build artifacts are checked in under `src/model_viewer/web/static/`; `pixi install` alone is enough to run, no Node required. `pixi run build-web` is only for changing the UI. |
| FastAPI WS in the same uvicorn loop as the producer's asyncio loop becomes a backpressure tangle | Medium | The producer Inspector posts to a `multiprocessing.Queue` (or `asyncio.Queue` if same loop), and the WS endpoint pulls from it. Server and producer can be the same process or different — wire protocol is identical. The default `serve` mode runs the server only; producers connect to it. |
| Zarr v3 ecosystem still maturing | Low | v3 is stable as of 2025-Q4; fallback path to v2 is one line if needed. Zarr is optional — disabling it costs only the full-tensor-download feature. |
| Hook overhead too high on real SmolVLA | Medium | All v1 demos run on a toy model. Real SmolVLA validation deferred to v2. The vault note quotes ~1-5 ms overhead per step which is acceptable. |
| pydantic v2 + Vue TS type drift | Low | Parity test in CI: dump the JSON Schema from pydantic and grep for required field names against `wire/snapshot.ts`. |
| WebSocket reconnect on browser tab refresh loses session context | Low | Session id is generated server-side, last 100 snapshots cached in a ring buffer, re-sent on reconnect. Documented behavior. |

## 10. Quality gates

- **Linting**: `ruff check` clean. Line length 100. `ruff format` enforced.
- **Type-checking**: `mypy --strict src/model_viewer/core src/model_viewer/sinks src/model_viewer/server src/model_viewer/persistence`. Connectors are `--ignore-missing-imports` since lerobot has no stubs.
- **Tests**: `pytest -q` in `default` env (no lerobot). All connectors tested with mocked module structures, never against real lerobot at unit-test level.
- **Smoke**: `pixi run posthoc -- --dry-run` exits 0; `pixi run serve --dry-run` exits 0.
- **Coverage target**: ≥ 90% on `core/`, ≥ 80% overall.
- **No emojis in source files** (per user global instructions).

## 11. Decisions locked (no re-asking)

- UI stack: **FastAPI + Vue 3 + Plotly.js**. Streamlit rejected.
- Wire: **JSON + base64 PNG over WS** for live; **safetensors** for full-tensor pulls.
- Persistence: **Zarr v3 + .ndjson mirror**.
- Standalone first; lerobot is an **extra** activated by `pixi install -e full`.
- v1 ships post-hoc and replay end-to-end; live-inference and live-training have API surface plus dummy demos.
- SmolVLA connector is a **stub with validated watch paths** + a fake test fixture; real-SmolVLA validation is v2.
- LeWM connector is **not in v1** (upstream training entrypoint missing; not worth scaffolding ahead of need). The architecture has a clean slot for it.
- Build artifacts (`src/model_viewer/web/static/`) are checked in; Node is only needed when editing UI source.

## 12. Open items punted to v2

(Echoed from research findings §11.)

- Multi-GPU rank-aware logging.
- TensorBoard / W&B sink bridges.
- Captum LayerGradCam / TransformerLens path-patching probes.
- Edge-device (Jetson) NVTX integration.
- LeWM connector (after upstream `train_world_model` lands).
- Real `lerobot-train` subprocess wrapper.
- Authentication / multi-user.
