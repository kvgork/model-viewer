#!/usr/bin/env bash
# Build the Vue UI into src/model_viewer/web/static/.
#
# v1 ships a zero-build vanilla-JS SPA, so this script is a no-op stub.
# Replace with the real build pipeline (npm install + vite build + rsync) when
# the Vue rewrite lands.

set -euo pipefail

cd "$(dirname "$0")/.."

if [[ ! -d web-src/src ]]; then
  echo "build_web: no Vue source yet — v1 ships a zero-build SPA."
  echo "Static artifacts already live in src/model_viewer/web/static/."
  exit 0
fi

echo "build_web: web-src/src/ exists — running real build (TODO: wire up Vite)."
exit 1
