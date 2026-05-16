# model-viewer — Architecture

A condensed reference. The deep version lives in `plans/project-plan.md`.

## System diagram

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
│  │  smolvla  │  leworldmodel (v2)  │  generic         │     │        │
│  └────────────────────────────────────────────────────┘     │        │
└─────────────────────────────────────────────────────────────┼────────┘
                                                              │
                  ┌───────────────────────────────────────────┼───────┐
                  ▼                                           ▼       ▼
         ┌────────────────────┐                  ┌────────────────────────┐
         │  WebSocketSink     │                  │  ZarrSink (persistence)│
         │  ws://.../ingest   │                  │  + NDJsonSink (mirror) │
         └─────────┬──────────┘                  └────────────────────────┘
                   │
                   ▼
       ┌──────────────────────────┐
       │  FastAPI server (uvi)    │
       │  WS  /ingest  /live      │
       │  GET /tensor/...         │
       │  POST /replay /posthoc   │
       │  GET /static/* (SPA)     │
       └─────────────┬────────────┘
                     │
                     ▼
              ┌──────────────┐
              │  Vanilla-JS  │
              │     SPA      │
              │ Plotly + CSS │
              └──────────────┘
```

## Package layout

```
src/model_viewer/
├─ core/          Inspector, HookManager, Summarizer, Snapshot schema, Session, WatchPath
├─ sinks/         Sink protocol, NDJsonSink, WebSocketSink, ZarrSink
├─ persistence/   Zarr v3 store, ndjson_replay
├─ server/        FastAPI app, /ingest /live /tensor /replay /posthoc routes
├─ connectors/    Opt-in adapters for specific model families
│   └─ lerobot/   smolvla (v1 stub), leworldmodel (v2)
├─ web/static/    Built UI (vanilla JS for v1)
├─ cli.py         model-viewer console entry
├─ logging.py
└─ _version.py
```

## Wire schema

`core/snapshot.py` defines a single pydantic v2 `Snapshot` class. Fields:

| Field | Type | Notes |
|---|---|---|
| `schema_version` | int | bumped on incompatible schema change |
| `session_id`, `step`, `wall_time_ms`, `phase` | metadata | required |
| `tensors[name]` | dict | per-layer stats + histogram + optional preview |
| `attention[name]` | dict | base64 PNG of attention heatmap |
| `io_input` / `io_output` | dict | per-modality I/O (image preview or value list) |
| `grads[name]` | dict | gradient norms (when backward hooks active) |
| `scalars` | dict | loss, lr, step_time_ms, etc. |
| `dropped_since_last` | int | producer-side backpressure counter |

The same JSON shape crosses three boundaries:
1. **WebSocket `/live`** — one JSON message per snapshot.
2. **NDJson file** — one line per snapshot.
3. **TS-side** (when the Vue UI lands) — `wire/snapshot.ts` will mirror this.

## Persistence formats

- **`.ndjson`** — line-delimited JSON snapshots. Cheap to capture, replay-friendly.
- **Zarr v3** (opt-in, `Inspector(archive=True)`) — full-tensor archive for the
  `/tensor/{session}/{step}/{layer}` safetensors download endpoint.

## Loose-coupling enforcement

1. `model_viewer.core` / `sinks` / `server` / `persistence` MUST NOT import lerobot.
2. `model_viewer.connectors.lerobot.*` lazy-imports lerobot inside function
   bodies only — top-level connector imports stay stdlib-only.
3. CI smoke (`tests/test_import.py`) confirms all subpackages import in the
   default env (no lerobot installed).

## Observe modes — v1 status

| Mode | Status | Notes |
|---|---|---|
| Post-hoc on checkpoint | ✅ full | `model-viewer posthoc --checkpoint <path>` end-to-end |
| Replay from logs | ✅ full | `model-viewer replay --ndjson <path>` |
| Live inference | ⚠ API + dummy | `mv.attach(model, ws://...)` works; real lerobot connector v2 |
| Live training | ⚠ API + dummy | same; lerobot-train wrapper script is v2 |

## Connector status

| Connector | v1 | v2 |
|---|---|---|
| Generic transformer (auto-detect) | minimal | full path inference |
| LeRobot SmolVLA | path-validated stub + fake fixture | real SmolVLAPolicy attach |
| LeRobot LeWorldModel | not present | full (after `lerobot.scripts.train_world_model` upstream) |
| LeRobot ACT / Diffusion Policy | not present | follow SmolVLA pattern |

## Design decisions log

- **UI: vanilla JS + CDN Plotly** over Streamlit / Vue+Vite. Reason: zero build
  step for v1, native WebSocket support, ~10kB total UI code.
- **Wire: JSON + base64 PNG** over msgpack / Arrow. Reason: zero JS-side decode
  dep, payloads stay <200 kB per snapshot at typical layer counts.
- **Persistence: Zarr v3 + ndjson** over HDF5. Reason: async-friendly, no
  GIL-bound h5py, future cloud-friendly.
- **Coupling: pixi features** over single mega-env. Reason: core install does
  not pull torch or lerobot; user can `pip install model-viewer[lerobot]` for
  the connector.
- **Server framework: FastAPI** over Flask / Tornado / aiohttp. Reason: native
  asyncio + WS + auto-docs + Pydantic alignment.

## Where to read more

- `plans/research-findings.md` — Phase 1 deep dive on hook injection, SmolVLA &
  LeWM internals, wire-protocol comparison.
- `plans/project-plan.md` — Phase 2 architecture with rationale per decision.
- `plans/implementation-plan.md` — Phase 3 task breakdown with acceptance
  gates.
- `CLAUDE.md` — session-time orientation: where things live, pitfalls.
- `USAGE.md` — runbooks for every mode.
