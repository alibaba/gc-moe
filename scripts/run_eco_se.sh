#!/bin/bash
# Run online ECO accuracy and decode benchmarks with fused shared experts.
set -euo pipefail
WORK_PATH=$(cd "$(dirname "$0")" && pwd)
export GC_MOE_ECO_SE_MODE=1
exec bash "$WORK_PATH/run_eco.sh" "$@"
