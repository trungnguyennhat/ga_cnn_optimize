#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work="${EDGE_GEM5_DIR:-$HOME/edge-gem5}"
exec python3 -m src.gem5_benchmark run \
    --gem5 "$work/gem5-v25.0.0.0/build/ARM/gem5.opt" \
    --binary "$work/inference-arm64" --pnnx "$work/venv/bin/pnnx" "$@"
