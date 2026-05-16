#!/usr/bin/env bash
# Run uvicorn + (future) vite dev server concurrently.
#
# v1 ships a zero-build vanilla-JS SPA, so this is just uvicorn with --reload.

set -euo pipefail

cd "$(dirname "$0")/.."

exec model-viewer serve --host 127.0.0.1 --port 8765
