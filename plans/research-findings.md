# model-viewer — Research Findings (Phase 1)

**Date:** 2026-05-16
**Author:** master-project-orchestrator (Opus)
**Scope:** Identify hook injection points in the LeRobot training and deploy stacks, characterize SmolVLA and LeWorldModel `nn.Module` structures, and crystallize design constraints for the model-viewer core.

---

## 1. Existing prior art (Second Brain)

The vault contains a synthesis note dated 2026-05-16 titled **"Model Introspection Tools — During Training and Inference"** (`05-Wiki/synthesis/2026-05-16-model-introspection-tools.md`). It is effectively a pre-baked design brief for this project. Salient points reused below:

- Four canonical introspection classes — static, live training, live inference, mechanistic — all of which appear in this project's required observe modes.
- The recommended **forward-hook + bounded asyncio.Queue + WebSocket** pattern is exactly the right shape for the live streaming requirement.
- **Pitfall list**: hook overhead, memory leaks, hook handle cleanup, full-tensor logging cost — all already catalogued.
- Recommended frontend stack for an MVP: **Streamlit** (1-day prototype) or **React + Plotly** (production). The vault precedent `lerobot-isaac-dashboard` uses Streamlit + Plotly + jinja2 with a **dual-render Tab pattern** (live UI and static HTML from the same `Tab.render(ctx, container=None)` code path). That pattern is directly reusable here for the "post-hoc on checkpoint" mode (static HTML report) vs the "live training/inference" mode (Streamlit).

The vault also has dedicated entity pages for `SmolVLA`, `LeWorldModel`, `LeRobot`, `Lerobot-Isaac-Dashboard`, and concepts `Dual-Render-Tab-Pattern`, `Empty-State-Loader-Contract`, `Soft-Import-Scaffolding-Pattern` — all proven idioms we will inherit.

## 2. SmolVLA — internal nn.Module structure

(From vault entity `SmolVLA.md` plus LeRobot 0.5.1 source layout pinned by the deploy package.)

- **Total:** 450 M params. Backbone: SmolLM2 (vision-language transformer, <1 B params). Action head: diffusion (DDPM-style continuous action prediction).
- **LeRobot path:** `lerobot.policies.smolvla.modeling_smolvla.SmolVLAPolicy` (the public policy class). Internally composed of:
  - `vlm` — `SmolVLM2-500M-Video-Instruct` from HuggingFace (`transformers.AutoModelForVision2Seq`). Layer hierarchy: `vlm.model.vision_model.encoder.layers[i]` (vision tower), `vlm.model.text_model.layers[i]` (language tower).
  - `expert` — the action expert head: a small transformer that consumes joint VLM features and predicts action chunks via diffusion. Key submodule names follow LeRobot's `_action_expert` attr.
  - `vlm_with_expert` — the joint module that LeRobot's `forward()` calls. Loss is diffusion MSE on action chunks.
- **Inputs:** dict-typed batch with keys `observation.images.<cam>` (float32 normalized RGB, shape `(B, T=1, 3, H, W)`), `observation.state` (proprio), `task` (string prompt), `action` (target for training), and `_is_pad` masks. From the training-repo CLAUDE.md: LeRobot 0.5.1 returns **float32 normalized** images, NOT uint8.
- **Outputs:** during training, returns `loss` plus dict of components. During inference (`select_action()`), returns a `(B, action_horizon, action_dim)` chunk.
- **Where to hook** (priority order for live-inference viewer):
  1. `policy.vlm.model.vision_model` final-block output — pre-projection visual feature map, useful for GradCAM and attention overlay.
  2. `policy.vlm.model.text_model.layers[-1].self_attn` — language-side attention; for the "what is the model looking at semantically" view.
  3. Each `vlm.model.vision_model.encoder.layers[i].self_attn` — per-head attention maps, the highest-signal interp surface.
  4. `policy._action_expert` output pre-diffusion — predicted action chunk distribution.
  5. The denoising trajectory of the diffusion head (intermediate `x_t` samples). Only useful in inference mode where multiple diffusion steps are observable.
- **Gradient hooks** (training): `register_full_backward_hook` on `vlm` (catches whole-backbone grad), and on each `vlm.model.vision_model.encoder.layers[i]` to confirm gradient flow reaches the vision tower (a known SmolVLA pitfall — must explicitly pass `--policy.load_vlm_weights=true` or the VLM is at random init; the viewer can prove healthy grads are flowing).

## 3. LeWorldModel — internal nn.Module structure

(From vault entity `LeWorldModel.md`.)

- ~15 M params, JEPA-style. Component decomposition:
  - **Context Encoder**: ViT-Tiny 12 layers, 3 heads, 192 d hidden, patch=14. Module path `model.context_encoder` (in `lucas-maes/le-wm`).
  - **Predictor**: 6-layer Transformer, 16 heads, AdaLN per layer; the AdaLN is the action-conditioning surface (scale/shift parameters generated from a 7-DOF action). Path `model.predictor`.
  - **Target encoder**: EMA copy of the context encoder. Used during training only.
- **Inputs:** HDF5-format batches (`pixels uint8 (T, H, W, C)`, `action float32 (T, A)`). 96×96 is the LeWM default preset.
- **Losses:** next-embedding prediction L2 + SIGReg (Epps-Pulley statistical isotropic Gaussian regularizer on 1024 random projections, λ=0.1).
- **Where to hook** (priority order):
  1. `model.context_encoder` output — the 192-d latent. Visualize as `(T, 192)` heatmap or as t-SNE/PCA scatter over an episode.
  2. Each `model.predictor.layers[i].adaln` parameters — visualize how strongly the action is steering the latent prediction at each layer.
  3. `model.predictor` final output — the predicted next embedding. Diff against target encoder output to visualize prediction error per layer.
  4. The SIGReg loss components — to see when the regularizer is fighting the predictor.
- **Note:** LeRobot 0.5.x does not yet ship `train_world_model` (gap documented in training repo). The connector ships the hook-attach code, but live-training observation against real LeWM training is **blocked upstream**. Post-hoc on checkpoint and replay modes are unaffected.

## 4. Hook injection points in `lerobot-isaac-training`

### Training entrypoint surface

- The repo uses a **subprocess-dispatch** pattern: `lerobot_isaac_adapters.train.main()` parses args, then forks `lerobot-train --policy.type=smolvla ...` and streams its stdout, scraping metric lines via regex (`metric_extractor.emit()`).
- **Implication for live-training hook injection:** the `lerobot-train` subprocess is opaque from outside — you cannot reach into its `nn.Module` instances directly. Two viable strategies:
  - **Strategy A — env-var monkeypatch wrapper.** Provide a `model-viewer-lerobot-train` console script that imports `lerobot.scripts.train` then registers a `@trainer.on_step_begin` (or equivalent) hook before delegating to `lerobot-train`'s `main()`. The wrapper reads `MODEL_VIEWER_SINK=ws://localhost:8765` from env and pushes activations there. This is the v1 target.
  - **Strategy B — replace the subprocess with an in-process call.** Modify `policy_lerobot.run()` to import `lerobot.scripts.train.train()` directly and attach `ActivationLogger(model)` from `model_viewer.core.attach`. More invasive; deferred.
- **Strategy A is locally compatible** with the existing adapters package — the user can just swap `lerobot-train` for `model-viewer-lerobot-train` in their own scripts. No modification to the training adapters required.

### Inference / deploy entrypoint surface

- `lerobot_isaac_deploy.session.DeploySession` invokes `robot-data-runner`'s three CLIs (`robot-data-run`, `robot-data-run-check`, `robot-data-run-eval`) via subprocess. Same opacity problem.
- `robot_data_runner.run.run_main()` is the in-process loop that loads the policy and steps it. **This is the natural injection point**: provide a `model-viewer-data-run` wrapper or, more cleanly, a small `--model-viewer-sink ws://...` flag PR upstream. For v1 we ship the wrapper script (no upstream PR required).
- **Loose coupling commitment:** the model-viewer package itself never imports `lerobot`, `robot_data_runner`, or `lerobot_isaac_*`. Connectors live behind `pixi add --feature lerobot` and are conditional imports.

## 5. Wire protocol — choice and rationale

### Constraint summary

| Constraint | Implication |
|---|---|
| Local-only, single-user | Auth is unnecessary. Loopback WebSocket is fine. |
| 30 Hz inference loop | Wire overhead per frame must be < 5 ms server-side. |
| Full tensors NOT shipped | Summaries only on the hot path. Full tensors via on-demand request. |
| Browser-side rendering | Must be JS-parseable. |
| Replay-able from disk | Must serialize losslessly to a typed columnar format. |

### Decision: **JSON + base64 PNG for live, Parquet/HDF5 for persistence**

- **Live channel**: a single WebSocket connection. Messages are line-delimited JSON, one per snapshot. A snapshot has the shape:
  ```json
  {
    "session_id": "...",
    "step": 1234,
    "wall_time_ms": 1731680000123,
    "phase": "train" | "infer" | "posthoc" | "replay",
    "tensors": {
      "<layer-name>": {
        "shape": [B, C, H, W],
        "dtype": "float32",
        "device": "cuda:0",
        "stats": { "mean": 0.12, "std": 0.34, "min": -2.1, "max": 2.4,
                   "p1": -1.8, "p50": 0.1, "p99": 1.9,
                   "sparsity": 0.03, "nans": 0, "infs": 0 },
        "histogram": { "bin_edges": [...32 floats...], "counts": [...32 ints...] },
        "preview": { "kind": "image" | "heatmap" | "scatter" | null,
                     "format": "png_b64" | null,
                     "data": "<base64>" | null }
      },
      ...
    },
    "attention": {
      "<attn-layer>": { "heads": 6, "q_len": 257, "k_len": 257,
                        "format": "png_b64", "data": "<base64>" }
    },
    "io": {
      "input": { "<cam>": { "format": "png_b64", "data": "..." } },
      "output": { "action": { "shape": [16,7], "values": [[...]] } }
    },
    "grads": { "<layer-name>": { "norm": 0.034, "max": 0.7, "nans": 0 } },
    "scalars": { "loss": 0.213, "lr": 1e-4, "step_time_ms": 33.1 }
  }
  ```
- **Why JSON + b64 PNG over msgpack/Arrow IPC for v1**:
  - Zero JS-side decoding library (msgpack would need `@msgpack/msgpack`; Arrow would need `apache-arrow-js`).
  - Snapshot payloads are < 200 kB at typical layer counts (10 watched layers × ~10 kB summary + 4 thumbnails @ ~30 kB each, well under 30 Hz budget).
  - Trivial to log to disk verbatim (`.ndjson`) and replay via "read file, push to same WS endpoint".
- **Full-tensor download** is a separate HTTP GET endpoint `/tensor/<session_id>/<step>/<layer>` returning **safetensors** binary (one tensor, well-defined format, browser fetch-able). Triggered by user click; not on the hot path.
- **Persistence format**: a **Zarr v3** store on disk for full-tensor archives (chunked, compressed, supports random access), plus an `.ndjson` mirror of the WebSocket stream for fast replay. Zarr was preferred over HDF5 because (a) async-friendly via `zarr.AsyncArray`, (b) no GIL-bound `h5py`, (c) better cloud-friendliness later. Parquet is *not* a good fit for high-dimensional tensors with variable shape per layer.

### Sampling discipline

The producer-side hook **always** ships the full summary (cheap — O(numel) reductions) plus a **1-frame-of-every-K** preview image (configurable, default K=5 at 30 Hz → 6 Hz of full previews). Full tensors are **never** sent on the hot path. This caps any single snapshot at < 200 kB and prevents the UI freeze pitfall.

## 6. UI stack — choice and rationale

### Options weighed

| Option | Pros | Cons |
|---|---|---|
| Streamlit (vault precedent: `lerobot-isaac-dashboard`) | Fastest MVP; reuses dual-render-tab pattern; team familiarity | Re-runs the whole script on every interaction; awkward for true live streaming (~1 Hz refresh cap); poor canvas/3D support |
| Gradio | Quick component reuse | Same re-run model as Streamlit; less control over layout |
| FastAPI + Vue 3 (Composition API + Pinia + Plotly.js) | True bidirectional WebSocket; live 30 Hz updates feasible; clean separation server/client; same backend can serve REST `/tensor/...` and WS `/live` | More boilerplate than Streamlit; needs a tiny vite build step |
| FastAPI + React | Same as Vue; bigger ecosystem | Larger bundle; not in vault precedent |
| Rerun.io | Best-in-class temporal/3D viewer | Not browser-native (desktop app + WASM viewer); harder to embed gradient/weight surfaces; not great for the "explore the model graph" view we want |

### Decision: **FastAPI (Python) + Vue 3 (TypeScript) frontend, served as a single uvicorn process.**

- **Why FastAPI**: native asyncio, `WebSocket` route is one decorator, OpenAPI for free, integrates with the bounded-queue hook pattern in two lines. Vault precedent for FastAPI backends in this user's ecosystem is implicit (the deploy session is subprocess-driven, but adding a server is trivial).
- **Why Vue 3 over React**: smaller bundle, simpler reactivity for stream-driven UI, single-file components are easier to scan for review; reactivity model fits "one snapshot replaces the whole frame state" pattern naturally.
- **Why not Streamlit**: the live-streaming requirement at 30 Hz forces real WebSocket, and Streamlit's full-rerun model fights this. Streamlit would be acceptable if we dropped to ~1 Hz refresh for *all* modes, but that loses the "I am watching the model think in real time" win.
- **Build pipeline**: Vite + vue-tsc. Production build is a static `dist/` shipped inside the wheel under `model_viewer/web/static/`. FastAPI serves it from there. Dev server proxies API to uvicorn for HMR.
- **Charting**: Plotly.js for histograms and heatmaps (same vault precedent as the dashboard); native `<canvas>` for the per-layer image previews and attention overlays.
- **Layout**: 3-pane — left: model tree (collapsible nn.Module hierarchy with watched-layer toggles), center: timeline + active layer detail (histogram, image preview, attention), right: scalars (loss/grad/lr) and I/O (input frame, output action).

## 7. Observe modes — feasibility map for v1

| Mode | v1 status | Cost to ship | Notes |
|---|---|---|---|
| Post-hoc on checkpoint | **Full** | Low | Reuses core hook framework with a synthetic single-step run; no networking complexity. SMOKE TEST mode. |
| Replay from logs | **Stub working** | Low | Reads the `.ndjson` capture and pushes it to the WS endpoint at the recorded wall-time-diff rate. |
| Inference time (live) | **Stub working with synthetic policy** | Medium | Provide `model_viewer.connectors.lerobot.attach_inference(policy)` API. End-to-end against `robot-data-runner` is deferred to v2; v1 demonstrates against an in-process dummy. |
| Training time (live) | **API present, scripted demo only** | Medium | Provide `model_viewer.attach(model, sink=...)` Python API; the SmolVLA wrapper script and the full LeRobot subprocess trickery is v2. |

This phasing satisfies the user's "post-hoc as smoke-test + one streaming mode (replay) + SmolVLA stub connector" instruction.

## 8. Hard requirements — confirmation

| Requirement | How v1 satisfies |
|---|---|
| Pixi package with proper tasks | `pixi.toml` with `run`, `dev`, `test`, `lint`, `fmt`, `build` tasks. |
| pyproject.toml + `src/model_viewer/` layout | Yes. |
| Model-agnostic core | `model_viewer.core.{Inspector, Watcher, Snapshot}` operates on any `torch.nn.Module`. |
| Standalone, no hard lerobot dep | `lerobot` lives in `[feature.lerobot]` only. Core import path never touches it. Soft-import discipline reused from vault precedent. |
| Live streaming via WS/SSE | FastAPI WebSocket `/live`. |
| Server-side summarization | `Snapshot.summarize()` returns mean/std/percentiles + histogram + downsampled preview, never the raw tensor. |
| On-demand full tensor download | `GET /tensor/{session}/{step}/{layer}` returns safetensors. |
| Persistent log to disk | `.ndjson` snapshot stream + Zarr v3 full-tensor archive (the latter opt-in via `Inspector(archive=True)`). |

## 9. Pitfalls and mitigations (carried from the vault synthesis)

| Pitfall | Mitigation in v1 |
|---|---|
| Hook overhead in tight loop | Bounded `WATCH_LIST`; toggle hooks via `Inspector.pause()`; hooks return early if queue full. |
| Memory leak from kept activations | `.detach().cpu()` immediately; `Snapshot.tensors` holds summaries only by default; full-tensor cache is LRU bounded. |
| `register_forward_hook` on wrong module | Connector ships **validated module paths** (string constants in `connectors/lerobot/paths.py`). Mismatch raises `WatchPathError` at attach time, not silently. |
| Live viewer can't keep up | Producer-side bounded `asyncio.Queue(maxsize=8)`; on `QueueFull`, drop the snapshot (consistent with vault recommendation). UI shows a "dropped N frames" badge. |
| Hooks remain after debugging | `Inspector` is a context manager: `with attach(model) as insp: ...` removes all handles on exit. |
| Attention shape ambiguity | Connector explicitly normalizes to `(batch, heads, q, k)` and asserts shape; SmolVLA path documented to be `attention.attn_weights` output of `transformers` MHA. |

## 10. Reference repo specifics that shaped the design

- **Loose coupling pattern** from `lerobot-isaac-deploy/pixi.toml`: it pins `lerobot==0.5.1` in its own env without affecting any other consumer. We mirror that — `model-viewer` core does not pin lerobot; `model-viewer[lerobot]` extra pins it to match what the user already has installed.
- **Pixi-features vs environments split** from `lerobot-isaac-training/pixi.toml`: heavy deps live in features and only get activated by named environments. We mirror that with `default`, `dev`, `lerobot`, `full` environments.
- **Subprocess-streaming-with-regex pattern** in `lerobot_isaac_adapters.targets._subprocess.stream_training_subprocess`: confirms that the cleanest way to reach into `lerobot-train` is to wrap it in our own console script, not to PR upstream. v1 ships the wrapper.
- **Dry-run discipline** from the training repo: every entrypoint must support `--dry-run` (print resolved command and exit 0). We adopt this for `model-viewer serve --dry-run` and the connector hook-attach helpers.
- **Soft-import scaffolding** (ADR-0003 from training repo): heavy deps lazy-imported inside functions. We use the same pattern: `_import_torch()`, `_import_lerobot()` helpers, so `import model_viewer` works with only `numpy + fastapi`.

## 11. Open questions deferred (NOT blockers for v1)

These are flagged but do not require user input to start coding:

- **Multi-GPU activations**: the v1 hook design assumes single-GPU. Multi-GPU (DDP/FSDP) requires rank-0-only logging and is a v2 concern.
- **TensorBoard / W&B sink adapters**: vault note recommends optional bridges. v1 ships only the native sink (WebSocket + Zarr); adapters are v2.
- **Mechanistic interp surfaces** (Captum LayerGradCam, TransformerLens path patching): v1 ships hook collection only; deeper interp tools plug in via `Inspector.add_probe()` in v2.
- **Authentication / multi-user**: explicit non-goal per request.
- **Edge / Jetson deploy**: NVTX integration deferred.

## 12. Inputs to the project plan (Phase 2)

The findings above lock the following into the project plan:

1. **Stack**: Python 3.10–3.12, PyTorch (lazy import), FastAPI, uvicorn, Vue 3 + Vite + TS + Plotly.js, Zarr v3, safetensors, pydantic v2, pytest. Optional: lerobot 0.5.1, h5py, transformers (only via lerobot extra).
2. **Layout**: `src/model_viewer/{core,connectors,server,persistence,web}/`.
3. **Wire protocol**: JSON + base64 PNG over WebSocket; safetensors over HTTP for full tensors.
4. **Persistence**: Zarr v3 + .ndjson.
5. **First observe mode shipped end-to-end**: post-hoc on checkpoint (smoke test). Second mode shipped: replay from logs.
6. **First connector**: `model_viewer.connectors.lerobot.smolvla` — a stub that knows SmolVLA's watch-list module paths and exposes `attach(policy, ...)`.
7. **Out of scope for v1**: full lerobot-train wrapper, LeWM live training (upstream gap), multi-user, edge profiling.
