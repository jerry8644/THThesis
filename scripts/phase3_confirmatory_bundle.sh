#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[confirmatory] Run learnability + ablation at tol=0.05 and tol=0.07"
echo "[confirmatory] win is fixed at 0.30 unless WIN is overridden"

WIN="${WIN:-0.30}"

echo "[1/4] MVP combo (tol=0.05)"
TOL="0.05" WIN="$WIN" ./scripts/phase3_mvp_combo_runner.sh

echo "[2/4] MVP combo (tol=0.07)"
TOL="0.07" WIN="$WIN" ./scripts/phase3_mvp_combo_runner.sh

echo "[3/4] EMD vs bandpass ablation (tol=0.05)"
TOL="0.05" WIN="$WIN" ./scripts/phase3_ablation_bpzc_runner.sh

echo "[4/4] EMD vs bandpass ablation (tol=0.07)"
TOL="0.07" WIN="$WIN" ./scripts/phase3_ablation_bpzc_runner.sh

echo "[confirmatory] done"

