# model-viewer — Session Orientation

**Purpose:** Standalone PyTorch model introspection — activations, gradients,
attention, I/O — with opt-in LeRobot connectors.

**Status (2026-05-16):** v0.1.0 alpha. Post-hoc + replay modes end-to-end.
Live training/inference connectors are stubbed.

---

## Where things live

| What | Path |
|---|---|
| Core hooks + summarize + Snapshot schema | `src/model_viewer/core/` |
| Sinks (NDJson, WebSocket, Zarr) | `src/model_viewer/sinks/` |
| FastAPI server (live WS, tensor, posthoc, replay) | `src/model_viewer/server/` |
| Persistence (Zarr archive, ndjson replay) | `src/model_viewer/persistence/` |
| Connectors (lerobot/smolvla — stub) | `src/model_viewer/connectors/` |
| Vue 3 SPA source | `web-src/` (built artifacts in `src/model_viewer/web/static/`) |
| Plans | `plans/research-findings.md` `plans/project-plan.md` `plans/implementation-plan.md` |
| Tests | `tests/` |
| Examples | `examples/` |

---

## How to run

```bash
pixi install              # core + dev
pixi run test
pixi run lint
pixi run python examples/posthoc_dummy.py
pixi run posthoc -- --checkpoint examples/dummy.pt --serve --save run.ndjson
pixi run replay -- --ndjson run.ndjson
pixi run dev-web          # uvicorn (when editing UI)
```

All CLI subcommands accept `--dry-run` — they print the resolved plan and exit 0.

---

## Loose-coupling rules (enforced by tests)

1. `model_viewer.core` / `sinks` / `server` / `persistence` MUST NOT import lerobot.
2. `model_viewer.connectors.lerobot.*` MAY import lerobot, but only inside function
   bodies (lazy). Top-level connector imports are restricted to typing + stdlib.
3. `pixi install` (default env) must allow `import model_viewer` and all subpackages
   without installing lerobot.

---

## Pitfalls (learned the hard way during the v1 build)

- **Hook handles leak** if you forget to `Inspector.detach()`. Use the context
  manager form `with mv.attach(model) as insp:` to avoid this.
- **`Inspector.matched_paths()` must be cached at `attach()`** so it survives
  `detach()`. The HookManager clears its `_matched` list on detach.
- **Inspector inside an async function**: use `await insp.astep()` (NOT
  `insp.step()`) when the sink is async (WS, ndjson). The sync `step()`
  schedules the sink write as a task and may return before the write lands;
  `detach()` drains pending tasks but it's still safer to use `astep()`
  explicitly when in async code.
- **`torch.save(custom_class)` fails to load from a different `__main__`.**
  Loading code can't find the class. Workaround for the toy example: use
  `nn.Sequential` (a built-in). Real users should use a connector that knows
  the model class.
- **FastAPI request bodies require module-scope BaseModel classes.** A
  BaseModel defined inside a route function is treated as a query parameter,
  not a JSON body — returns 422 Unprocessable Entity. Keep all request schemas
  in the module's top-level namespace.
- **`lerobot==0.5.1` cannot solve in the same pixi env as conda-forge's
  current `packaging` and `setuptools` pins.** v1 declares the connector as a
  `pip install model-viewer[lerobot]` extra rather than a pixi env. When
  upstream lerobot relaxes its pins, restore a `full` pixi env.
- **Full-tensor logging is opt-in.** By default only summary stats + downsampled
  previews cross the WS hot path. Enable `Inspector(archive=True)` to also
  write full tensors to Zarr.
- **Built UI artifacts are checked in** under `src/model_viewer/web/static/`.
  `pixi install` alone is enough to serve the UI — no Node required unless you
  edit the UI source.
- **No-op when torch is missing.** Core imports succeed even without torch
  installed, but `attach()` raises a clear error when a torch module is passed.

---

## Vault context

| Topic | Vault page |
|---|---|
| Model introspection design brief | `[[2026-05-16-model-introspection-tools]]` |
| SmolVLA architecture | `[[SmolVLA]]` |
| LeWorldModel architecture | `[[LeWorldModel]]` |
| Dual-render Tab pattern (precedent) | `[[Dual-Render-Tab-Pattern]]` |
| Soft-import discipline (precedent) | `[[Soft-Import-Scaffolding-Pattern]]` |
