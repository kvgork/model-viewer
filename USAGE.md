# model-viewer — Usage

Full recipe set for each observe mode plus dev workflows.

## Prerequisites

```bash
pixi install              # default — core + dev (no lerobot)
# OR
pixi install -e full      # also installs lerobot==0.5.1[smolvla]
```

## 1. Post-hoc on a checkpoint (smoke test mode)

Inspect a saved model with a single forward pass. Fastest mode to verify install.

```bash
# Make a toy checkpoint
pixi run python examples/posthoc_dummy.py

# Inspect it — opens browser at http://localhost:8765
pixi run posthoc -- --checkpoint examples/dummy.pt --serve --save run.ndjson
```

The browser shows: model tree (left), timeline + active layer detail (center),
scalars + I/O (right). Click a layer in the tree to focus its activation
histogram, image preview (if 2D/3D), and attention heatmap (if applicable).

## 2. Replay a captured session

Re-stream an `.ndjson` from disk as if it were live. Useful for sharing a debug
session with a teammate or scrubbing through training history.

```bash
pixi run replay -- --ndjson run.ndjson --speed 1.0
# --speed 0.1 = 10x slow-motion; --speed 10 = 10x fast-forward
```

## 3. Live training (in-process Python API)

```python
import model_viewer as mv
from your_training import model, dataloader, optimizer, compute_loss

with mv.attach(model,
               watch=["*.encoder.*.self_attn", "*.action_head"],
               sink="ws://localhost:8765/ingest") as insp:
    for step, batch in enumerate(dataloader):
        out = model(batch)
        loss = compute_loss(out, batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        insp.step(
            loss=loss.item(),
            lr=optimizer.param_groups[0]["lr"],
        )
```

Then in another terminal:

```bash
pixi run serve            # http://localhost:8765
```

## 4. Live inference (in-process Python API)

```python
import model_viewer as mv

with mv.attach(policy, watch=DEFAULT_WATCH, sink="ws://localhost:8765/ingest") as insp:
    for obs in observation_stream():
        action = policy(obs)
        insp.step()       # advances step counter even without scalars
        send_action(action)
```

## 5. SmolVLA connector (preview — requires `pixi install -e full`)

```python
from model_viewer.connectors.lerobot.smolvla import attach_smolvla
# This works in default env at import time. The attach call lazy-imports lerobot.

with attach_smolvla(policy, sink="ws://localhost:8765/ingest") as insp:
    ...
```

See `examples/smolvla_attach_sketch.py` for the full annotated example.

## Dev workflow — editing the UI

```bash
pixi run dev-web          # starts uvicorn (8765) + vite dev server (5173)
# Edit web-src/ — changes hot-reload via vite
# When happy:
pixi run build-web        # rebuilds src/model_viewer/web/static/
```

## Troubleshooting

- **"WatchPath not found"** — your declared `watch=[...]` glob does not match any
  module in your model. Print the model first (`print(model)`) to discover paths.
- **"Frame dropped"** badge in UI — producer is faster than the WS consumer; the
  producer drops snapshots silently when the asyncio queue is full. Reduce
  `watch=` list size or sample less often.
- **No image previews shown** — `pillow` is missing. `pixi install` should pull
  it in; if you're using a non-pixi env, run `pip install pillow`.
- **`import model_viewer` fails with `ModuleNotFoundError: zarr`** — Zarr 3 has
  not been installed. Pixi handles this automatically; if you went pip-direct,
  run `pip install zarr>=3.0`.
