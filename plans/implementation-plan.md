# model-viewer — Implementation Plan (Phase 3)

**Date:** 2026-05-16
**Author:** master-project-orchestrator (Opus)
**Input:** `plans/project-plan.md` (Phase 2, already implementation-plan-fidelity)
**Mode:** implementation (NOT learning)
**Executor target:** Sonnet, sequential per phase; tasks marked `[P]` parallelizable within a phase.

---

## Conventions

- All file paths are **absolute** (rooted at `/home/koen/workspaces/model-viewer/`).
- Each task ends with `git add <files> && git commit -m "<scope>: <message>"`.
- Run `pixi run test && pixi run lint` after every phase. Phase blocks the next phase if these fail.
- The Vue UI runs only when `nodejs` is on the path; CI uses pixi's pinned nodejs.
- `--dry-run` must exit 0 on all CLI subcommands at all times after P3.

---

## P0 — Skeleton

| # | Task | Files | Acceptance |
|---|---|---|---|
| P0.1 | Write pixi.toml (per project-plan §7) | `/home/koen/workspaces/model-viewer/pixi.toml` | `pixi info` lists env `default` and `full` |
| P0.2 | Write pyproject.toml (hatchling, src layout, console_scripts: `model-viewer = model_viewer.cli:main`) | `pyproject.toml` | `python -m hatchling build` succeeds (wheel + sdist) |
| P0.3 | Write `src/model_viewer/__init__.py` (re-exports + version), `_version.py`, `logging.py`, `cli.py` stub with `--dry-run` on every subcommand | `src/model_viewer/{__init__,_version,logging,cli}.py` | `python -c "import model_viewer; print(model_viewer.__version__)"` works |
| P0.4 | Create empty package directories with `__init__.py`: `core/`, `sinks/`, `server/`, `persistence/`, `connectors/`, `connectors/lerobot/` | as named | `python -c "import model_viewer.core, model_viewer.sinks, model_viewer.server, model_viewer.persistence, model_viewer.connectors, model_viewer.connectors.lerobot"` works |
| P0.5 | Write hello-test `tests/test_import.py` + `tests/conftest.py` | as named | `pixi run test` shows 1 passing test |
| P0.6 | Write top-level README.md, CLAUDE.md, USAGE.md stubs | as named | files exist, > 100 chars each |

**Commit:** `P0: project skeleton — pixi, pyproject, src layout, hello test`

---

## P1 — Core

| # | Task | Files | Acceptance |
|---|---|---|---|
| P1.1 [P] | Implement `Snapshot` pydantic schema (per project-plan §4 wire fields) | `src/model_viewer/core/snapshot.py` | Schema round-trips JSON cleanly; required fields enforced |
| P1.2 [P] | Implement `WatchPath` parser (glob `*.encoder.*.self_attn` → matcher predicate) | `src/model_viewer/core/paths.py` | Unit tests with synthetic module trees |
| P1.3 [P] | Implement `Session` (id, monotonic step, clock) | `src/model_viewer/core/session.py` | Tests for monotonic increment + uniqueness |
| P1.4 | Implement `summarize()` (mean/std/min/max/p1/p50/p99/sparsity/nans/infs/histogram, optional PNG preview for 2D/3D tensors) | `src/model_viewer/core/summarize.py` | Tests for: 1-D, 2-D (image-shaped), 3-D, 4-D (B,C,H,W), edge cases (all-zero, NaN, single-elem) |
| P1.5 | Implement `HookManager` (register forward + backward hooks by WatchPath; detach all on close) | `src/model_viewer/core/hooks.py` | Test against a 3-layer toy MLP: 3 hooks fire per forward pass; 0 leftover handles after detach |
| P1.6 | Implement `Inspector` (context manager API; ties HookManager + Summarizer + SinkRouter; `.step()` builds and routes Snapshot) | `src/model_viewer/core/inspector.py` | Integration test: toy model + NDJsonSink → file has 1 valid Snapshot per step |
| P1.7 | Expose `attach()` and `Inspector` at top level | `src/model_viewer/__init__.py` | `from model_viewer import attach, Inspector` works |

**Tests required:** `test_core_snapshot_schema.py`, `test_core_paths.py`, `test_core_summarize.py`, `test_core_hooks.py`, `test_core_inspector.py` (uses tiny `nn.Sequential([Linear(8,4), Linear(4,2)])`).

**Commit:** `P1: core hook framework — Inspector, HookManager, Summarizer, Snapshot schema`

---

## P2 — Sinks + persistence

| # | Task | Files | Acceptance |
|---|---|---|---|
| P2.1 [P] | Define `Sink` protocol + `SinkRouter` (fan-out, drop-on-backpressure) | `src/model_viewer/sinks/base.py` | Mypy `--strict` clean; tests for fan-out and drop semantics |
| P2.2 [P] | Implement `NDJsonSink` (gzip-on-close, append-mode) | `src/model_viewer/sinks/ndjson.py` | Write 100 snapshots, reopen and parse all 100 |
| P2.3 [P] | Implement `WebSocketSink` (async client; bounded `asyncio.Queue(maxsize=8)`; drop on full) | `src/model_viewer/sinks/websocket.py` | Unit test against an in-process echo WS server |
| P2.4 | Implement `ZarrSink` + `zarr_store.open_store/append/close` (Zarr v3, opt-in via `Inspector(archive=True)`) | `src/model_viewer/sinks/zarr.py`, `src/model_viewer/persistence/zarr_store.py` | After 10 steps with 2 watched layers: store has 2 groups, each with shape `(10, ...)` activation arrays + stats.parquet |
| P2.5 | Implement `ndjson_replay.iter_snapshots(path, speed)` + `replay_to_sink(path, sink, speed)` | `src/model_viewer/persistence/ndjson_replay.py` | Replay a 100-snapshot file to a list-sink; order + count preserved; speed=10x finishes in 1/10 of wall time |

**Tests required:** `test_sinks_base.py`, `test_sinks_ndjson.py`, `test_sinks_websocket.py`, `test_sinks_zarr.py`, `test_persistence_zarr.py`, `test_persistence_ndjson_replay.py`.

**Commit:** `P2: sinks + persistence — NDJson, WebSocket, Zarr archive, replay engine`

---

## P3 — Server (FastAPI)

| # | Task | Files | Acceptance |
|---|---|---|---|
| P3.1 | Implement `app.py` (FastAPI factory + lifespan with shared `SessionRegistry`) | `src/model_viewer/server/app.py` | `TestClient(app).get("/version")` returns 200 |
| P3.2 [P] | Implement `/live` WebSocket route (ingest from producer + broadcast to browser; 100-snapshot ring buffer per session for reconnect catch-up) | `src/model_viewer/server/live.py` | TestClient WS handshake works; one snapshot in, one snapshot out, < 50 ms |
| P3.3 [P] | Implement `GET /tensor/{session_id}/{step}/{layer}` — reads from ZarrSink archive, returns safetensors blob | `src/model_viewer/server/tensor.py` | Round-trip: ZarrSink writes step=0 layer=A; GET returns valid safetensors; `safetensors.torch.load(blob)` yields the same tensor |
| P3.4 [P] | Implement `POST /posthoc` — loads checkpoint, runs one forward, captures Snapshots | `src/model_viewer/server/posthoc.py` | Posthoc against a `torch.save`'d toy CNN produces ≥ 1 Snapshot on /live |
| P3.5 [P] | Implement `POST /replay` — drives `ndjson_replay` into `/live` | `src/model_viewer/server/replay.py` | Replay an NDJson file → snapshots appear on /live in order |
| P3.6 | Mount `/static` from `src/model_viewer/web/static/` (404-tolerant if not built yet) | `src/model_viewer/server/app.py` | If `static/` exists, GET `/` returns the SPA index; else returns 404 with helpful message |
| P3.7 | Implement `model-viewer serve` CLI (default port 8765 to match vault example, host 127.0.0.1, `--dry-run` prints resolved uvicorn cmd) | `src/model_viewer/cli.py` | `model-viewer serve --dry-run` exits 0 with the planned uvicorn invocation |

**Tests required:** `test_server_app.py`, `test_server_live.py`, `test_server_tensor.py`, `test_server_replay.py`, `test_server_posthoc.py`, `test_cli.py` (covers `--dry-run` for all subcommands).

**Commit:** `P3: FastAPI server — /live WS, /tensor safetensors, /posthoc, /replay, CLI serve`

---

## P4 — Web UI shell (Vue)

| # | Task | Files | Acceptance |
|---|---|---|---|
| P4.1 | Scaffold Vite + Vue 3 + TS project under `/home/koen/workspaces/model-viewer/web-src/` | `web-src/{package,vite.config,tsconfig,index.html}` | `npm install && npm run build` produces a `dist/` |
| P4.2 [P] | Write `wire/snapshot.ts` (hand-mirror of pydantic Snapshot) + `wire/ws.ts` (auto-reconnect, dropped-frame counter) | `web-src/src/wire/{snapshot,ws}.ts` | Hand-compile snapshot from a JSON sample; unit-test with vitest |
| P4.3 [P] | Implement `stores/session.ts` (Pinia store: WS connection, snapshot history ring buffer) + `stores/selection.ts` | `web-src/src/stores/*.ts` | Stores update reactively on incoming snapshots |
| P4.4 [P] | Implement `App.vue` + 5 components (`ModelTree`, `Timeline`, `LayerPanel`, `ScalarsPanel`, `IOPanel`) | `web-src/src/{App.vue,components/*.vue}` | App mounts, three panes visible, "connecting…" badge until first snapshot |
| P4.5 [P] | Implement Plotly chart builders (`ui/histogram.ts`, `ui/heatmap.ts`, `ui/actiondist.ts`) | `web-src/src/ui/*.ts` | Unit tests build a Plotly trace object from a sample stats object |
| P4.6 | Wire `LayerPanel` to render histogram + image preview + attention heatmap from a `Snapshot.tensors[name]` | `web-src/src/components/LayerPanel.vue` | Visual smoke: feed one snapshot, see all three sub-views |
| P4.7 | Build script `scripts/build_web.sh` and dev script `scripts/dev_web.sh` (concurrent uvicorn + vite) | `scripts/{build_web,dev_web}.sh` | `pixi run build-web` populates `src/model_viewer/web/static/`; `pixi run dev-web` starts both servers |
| P4.8 | Commit built `dist/` to `src/model_viewer/web/static/` so non-Node users can run | `src/model_viewer/web/static/{index.html,assets/*}` | Fresh `pixi install` in `default` env can run `model-viewer serve` and browser shows UI |

**Tests required:** Vitest tests for `wire/`, `stores/`, `ui/`. Component tests are deferred (visual smoke via P5 is sufficient for v1).

**Commit:** `P4: Vue 3 SPA — model tree, timeline, layer panel, scalars + IO, Plotly charts`

---

## P5 — Post-hoc mode end-to-end (smoke test mode)

| # | Task | Files | Acceptance |
|---|---|---|---|
| P5.1 | Write `examples/posthoc_dummy.py` (toy CNN: `Conv2d → ReLU → Conv2d → AdaptiveAvgPool → Linear`; saves checkpoint to `dummy.pt`) | `examples/posthoc_dummy.py` | Script runs in `default` env (torch via `feature.dev`); saves a `.pt` |
| P5.2 | Implement `connectors/lerobot/checkpoint.py:load_checkpoint(path)` (generic torch.load; uses `weights_only=True` for safety) | `src/model_viewer/connectors/lerobot/checkpoint.py` | Loads the dummy.pt; returns an `nn.Module` |
| P5.3 | Wire `model-viewer posthoc --checkpoint dummy.pt` to: load → attach Inspector → run one forward with random input → emit snapshots to `/live` of a started server | `src/model_viewer/cli.py`, `src/model_viewer/server/posthoc.py` | End-to-end: `pixi run posthoc -- --checkpoint examples/dummy.pt --serve` opens browser, shows 5+ snapshots |
| P5.4 | Document the smoke run in USAGE.md | `USAGE.md` | "Quick start: post-hoc on a dummy model" recipe runs as written |

**Commit:** `P5: post-hoc observe mode end-to-end — dummy CNN smoke test`

---

## P6 — Replay mode end-to-end

| # | Task | Files | Acceptance |
|---|---|---|---|
| P6.1 | Add `--save NDJSON_PATH` flag to `posthoc` so the smoke run produces a captured file | `src/model_viewer/cli.py` | `pixi run posthoc -- --checkpoint ... --save run.ndjson` writes a parseable file |
| P6.2 | Wire `model-viewer replay --ndjson run.ndjson [--speed 1.0]` to drive `/replay` | `src/model_viewer/cli.py` | `pixi run replay -- --ndjson run.ndjson` opens browser, shows same snapshots as P5 |
| P6.3 | Document in USAGE.md | `USAGE.md` | "Replay a captured session" recipe runs as written |

**Commit:** `P6: replay observe mode end-to-end — re-stream captured ndjson`

---

## P7 — SmolVLA stub connector

| # | Task | Files | Acceptance |
|---|---|---|---|
| P7.1 | Document SmolVLA watch paths as constants in `connectors/lerobot/smolvla.py` (per research-findings §2) | `src/model_viewer/connectors/lerobot/smolvla.py` | Module imports in `default` env (lerobot NOT installed) |
| P7.2 | Implement `attach_smolvla(policy, sink, watch=DEFAULT_SMOLVLA_WATCH)` helper that validates paths exist on the module + delegates to `Inspector` | same | Raises `WatchPathError` with the missing-path list if any path is absent |
| P7.3 | Write a fake-SmolVLA `nn.Module` test fixture that mirrors the path hierarchy (`vlm.model.vision_model.encoder.layers[i].self_attn`, `_action_expert`) | `tests/conftest.py` (fixture `fake_smolvla`) | Fixture builds a 25-param toy module with the exact attribute paths |
| P7.4 | Write `test_connectors_lerobot_smolvla.py`: attach to fake-SmolVLA, run forward, assert ≥ 4 hooks fired and Snapshot has expected layer names | `tests/test_connectors_lerobot_smolvla.py` | All assertions green |
| P7.5 | Write `examples/smolvla_attach_sketch.py` — heavy-commented but importable demonstration with `if __name__ == "__main__":` guarded by `_check_lerobot_available()` | `examples/smolvla_attach_sketch.py` | File imports clean in `default`; running prints "lerobot not installed; install with `pixi install -e full`" |

**Commit:** `P7: SmolVLA stub connector — validated watch paths + fake-module test fixture`

---

## P8 — Docs + final polish

| # | Task | Files | Acceptance |
|---|---|---|---|
| P8.1 [P] | Finalize `README.md` (quickstart, install, observe modes, screenshot placeholder) | `README.md` | Reads top-to-bottom; all commands work from a clean `pixi install` |
| P8.2 [P] | Finalize `USAGE.md` (full per-mode recipes) | `USAGE.md` | Covers posthoc, replay, smolvla connector sketch, dev-web |
| P8.3 [P] | Finalize `ARCHITECTURE.md` (distill project-plan.md §1–§5) | `ARCHITECTURE.md` | Concise; references plan files for depth |
| P8.4 [P] | Finalize `CLAUDE.md` (orientation; vault link table; pitfalls) | `CLAUDE.md` | Mirrors style of `lerobot-isaac-training/CLAUDE.md` (lighter — one package, not 8) |
| P8.5 | `pixi run test && pixi run lint` final pass | — | Both green |
| P8.6 | Final commit with version bump to 0.1.0 if appropriate | `src/model_viewer/_version.py` | Wheel build succeeds |

**Commit:** `P8: docs + polish — README, USAGE, ARCHITECTURE, CLAUDE`

---

## Parallelization summary

- **Inside P1**: P1.1 / P1.2 / P1.3 can run in parallel (independent files). P1.4 + P1.5 sequential. P1.6 + P1.7 after.
- **Inside P2**: P2.1 / P2.2 / P2.3 parallel. P2.4 + P2.5 sequential.
- **Inside P3**: P3.2 / P3.3 / P3.4 / P3.5 parallel after P3.1.
- **Inside P4**: P4.2 / P4.3 / P4.4 / P4.5 parallel after P4.1.
- **Across phases**: sequential. Each phase's commit is the gate.

---

## Specialist routing (none required for v1)

This task has no domain specialist need that the orchestrator cannot cover at Opus depth — the relevant domains (FastAPI, Vue, PyTorch hooks, pixi packaging, Zarr) are general engineering. No `lerobot-specialist` consult needed because we never import real lerobot in v1; the SmolVLA paths come from research-findings.md.

---

## Acceptance gates per phase

After each phase, the executor must verify:

1. `pixi run test` — all tests pass.
2. `pixi run lint` — clean.
3. `python -c "import model_viewer"` works in `default` env.
4. Phase-specific deliverable from the table above.
5. Git commit lands with the message scheme `Pn: <short summary>`.

If any gate fails, execution halts and the `debugging` skill is invoked (per master-orchestrator failure-handling).

---

## Out of scope for v1 (re-confirmed)

- LeWM connector (gap: upstream `lerobot.scripts.train_world_model` not shipped).
- Real `lerobot-train` subprocess wrapper.
- W&B / TensorBoard sink bridges.
- Captum / TransformerLens probes.
- Multi-GPU rank-aware logging.
- Authentication.
- Edge / Jetson profiling.

These have known landing slots in the architecture; v2 plan will cherry-pick.
