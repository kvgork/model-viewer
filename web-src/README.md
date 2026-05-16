# model-viewer UI source

The v1 shipped UI is a **zero-build vanilla-JS SPA** living in
`src/model_viewer/web/static/`. It loads Plotly from a CDN and uses native ES
modules — no Node toolchain required to run.

This `web-src/` directory is reserved for a future Vue 3 + Vite rewrite when
the UI grows beyond what hand-rolled JS comfortably supports. Until then it is
intentionally empty.

When a Vue version lands, the build pipeline will be:

```bash
pixi run build-web   # runs: cd web-src && npm install && npm run build &&
                     #       rsync -a web-src/dist/ ../src/model_viewer/web/static/
```

The wire schema lives in `../src/model_viewer/core/snapshot.py`. A TypeScript
mirror (`web-src/src/wire/snapshot.ts`) will be kept in sync by hand for now;
later via `datamodel-code-generator`.
