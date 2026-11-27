#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo_root/scripts/env.sh"
label=${1:-"run-$(date -u +%Y%m%dT%H%M%SZ)"}
if (( $# > 0 )); then shift; fi
python3 "$repo_root/kernels/moe/benchmark.py" \
  --baseline "$repo_root/build/baseline/moe_ame.elf" \
  --candidate "$repo_root/build/candidate/moe_ame.elf" \
  --rounds 2 --output "$repo_root/build/benchmarks/$label" "$@"
