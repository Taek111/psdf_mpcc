#!/usr/bin/env bash
set -euo pipefail

run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ACADOS_SOURCE_DIR="$HOME/projects/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
for mode in "$@"; do
    "$HOME/anaconda3/envs/pp/bin/python" -u "$run_dir/compare_navigation.py" "$mode" >"$run_dir/$mode.log" 2>&1
done
