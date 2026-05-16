# model-viewer

Standalone tool to inspect AI model internals during training and inference.

Shows what data flows where — **activations**, **gradients**, **attention maps**, and
**inputs/outputs** — for any `torch.nn.Module`. Model-agnostic core, with first-class
opt-in connectors for LeRobot SmolVLA and LeWorldModel.

> Status: **v0.1.0** — alpha. Post-hoc and replay observe modes are end-to-end.
> Live training/inference connectors are sketched but not yet wired against real LeRobot
> training scripts. See `plans/research-findings.md` and `plans/project-plan.md` for the
> full v1 / v2 scope split.

## Install

```bash
git clone https://github.com/kvgork/model-viewer
cd model-viewer
pixi install                  # core + dev deps
pixi install -e full          # also installs lerobot==0.5.1[smolvla] for the connector
```

## Quick start — post-hoc on a checkpoint

```bash
# Save a toy CNN checkpoint
pixi run python examples/posthoc_dummy.py

# Inspect it
pixi run posthoc -- --checkpoint examples/dummy.pt --serve --save run.ndjson
# → open http://localhost:8765 in a browser
```

## Quick start — replay a captured session

```bash
pixi run replay -- --ndjson run.ndjson
# → open http://localhost:8765 in a browser
```

## Public API

```python
import model_viewer as mv

with mv.attach(model,
               watch=["*.encoder.*.self_attn", "*.action_head"],
               sink="ws://localhost:8765/ingest") as insp:
    for batch in loader:
        out = model(batch)
        loss = compute_loss(out, batch)
        insp.step(loss=loss.item(), lr=optim.param_groups[0]["lr"])
```

See `USAGE.md` for the full per-mode recipe set.

## Architecture

See `ARCHITECTURE.md` for the system diagram and component layout, or the deeper
`plans/project-plan.md` for the design rationale.

## License

MIT.
