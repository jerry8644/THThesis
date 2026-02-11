#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_crossplacement_${TAG}"
mkdir -p "$OUT"

echo "[crossplacement] out=$OUT"

echo "[1/5] extract any phyphox ZIPs (left/handheld/bag if present)"
./.venv/bin/python scripts/phyphox_extract_zips_to_raw_data.py \
  --only-prefix iphone_walk_left_pocket_ \
  --only-prefix iphone_walk_handheld_ \
  --only-prefix iphone_walk_bag_ \
  --out-report "$OUT/01_phyphox_extract.md" >/dev/null

echo "[2/5] Phase2D benchmark (per placement, magnitude)"
bench_one () {
  local placement="$1"
  shift
  local outdir="$OUT/phase2D_${placement}"
  mkdir -p "$outdir"
  # Build dataset list in a temp file to preserve spaces (Data 1/2/3).
  local tmp="$OUT/.datasets_${placement}.txt"
  : >"$tmp"
  while [ "$#" -gt 0 ]; do
    local prefix="$1"
    shift
    ./.venv/bin/python - <<PY >>"$tmp"
from pathlib import Path
root=Path("data/raw")
prefix="$prefix"
paths=sorted(root.glob(f"{prefix}*/Data */Raw Data.csv"))
for p in paths:
    print(str(p.parent.relative_to(root)))
PY
  done
  if [ ! -s "$tmp" ]; then
    echo "  - $placement: no datasets found (skip)"
    return 0
  fi
  # Preserve spaces in "Data 1/2/3" by reading as an array (bash 3 compatible).
  DATASETS=()
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    DATASETS+=("$line")
  done <"$tmp"
  ./.venv/bin/python scripts/phase2d_event_proxy_benchmark.py \
    --methods emd_zero_crossing derivative_phase highband_energy_peaks energy_ratio \
    --anchors magnitude \
    --target magnitude \
    --controls real shuffled_anchor shuffled_target random_events \
    --min-sep-sec 0.40 \
    --window-sec 0.30 \
    --output-dir "$outdir" \
    --datasets "${DATASETS[@]}" \
    --seed 0 \
    >"$outdir/run.log" 2>&1
  echo "  - $placement: $outdir"
}

# right pocket baseline (avoid matching left_pocket/handheld names)
bench_one right_pocket_baseline "iphone_walk_slow_60_sec" "iphone_walk_normal_60_sec" "iphone_walk_fast_60_sec"
bench_one left_pocket "iphone_walk_left_pocket_"
bench_one handheld "iphone_walk_handheld_"

if ls data/raw/iphone_walk_bag_*/*/Raw\ Data.csv >/dev/null 2>&1; then
  bench_one bag "iphone_walk_bag_"
fi

echo "[3/5] Phase3 event labels"
./.venv/bin/python scripts/phase3_prepare_event_labels.py \
  --output-dir "$OUT/event_labels" \
  --include-random \
  --seed 0 \
  >"$OUT/03_prepare.log" 2>&1

echo "[4/5] Phase3 learnability (logreg) + refined events (student)"
run_learn_and_refine () {
  local placement="$1"
  shift
  local outp="$OUT/phase3_${placement}"
  mkdir -p "$outp"
  for proxy in emd_zero_crossing_magnitude derivative_phase_magnitude; do
    local mdir="$outp/learn__${proxy}"
    mkdir -p "$mdir"
    ./.venv/bin/python scripts/phase3_learnability_logreg.py \
      --events-dir "$OUT/event_labels" \
      --proxy "$proxy" \
      --signal magnitude \
      "$@" \
      --label-tol-sec 0.07 \
      --half-window-sec 0.30 \
      --epochs 200 \
      --seed 0 \
      --output-dir "$mdir" \
      >"$mdir/run.log" 2>&1

    local rdir="$outp/refined__${proxy}"
    mkdir -p "$rdir"
    ./.venv/bin/python scripts/phase3_refine_logreg_events.py \
      --model-dir "$mdir" \
      --signal magnitude \
      "$@" \
      --half-window-sec 0.30 \
      --smooth-sec 0.05 \
      --min-sep-sec 0.40 \
      --template-window-sec 0.30 \
      --output-dir "$rdir" \
      >"$rdir/run.log" 2>&1
  done
}

run_learn_and_refine right_pocket_baseline \
  --dataset-prefix "iphone_walk_slow_60_sec/" \
  --dataset-prefix "iphone_walk_normal_60_sec/" \
  --dataset-prefix "iphone_walk_fast_60_sec/"

run_learn_and_refine left_pocket --dataset-prefix "iphone_walk_left_pocket_"
run_learn_and_refine handheld --dataset-prefix "iphone_walk_handheld_"

if ls data/raw/iphone_walk_bag_*/*/Raw\ Data.csv >/dev/null 2>&1; then
  run_learn_and_refine bag --dataset-prefix "iphone_walk_bag_"
fi

echo "[5/5] write one-page summary"
OUT="$OUT" ./.venv/bin/python - <<'PY' >"$OUT/summary.md"
import json
import os
from pathlib import Path

import pandas as pd

out = Path(os.environ["OUT"])

def summarize_refined(ref_dir: Path):
    df = pd.read_csv(ref_dir / "refined_events_summary.csv")
    df = df[df["speed"].isin(["slow", "normal", "fast"])].copy()
    g = df.groupby("speed")["ipi_mean"].mean()
    slow = float(g.get("slow", float("nan")))
    normal = float(g.get("normal", float("nan")))
    fast = float(g.get("fast", float("nan")))
    ipi_ok = bool((slow > normal > fast)) if all(pd.notna([slow, normal, fast])) else False
    corr = float("nan")
    cpath = ref_dir / "template_corr_by_speed.csv"
    if cpath.exists():
        c = pd.read_csv(cpath)
        if "corr" in c.columns and len(c["corr"]):
            corr = float(c["corr"].mean())
    return slow, normal, fast, ipi_ok, corr


placements = ["right_pocket_baseline", "left_pocket", "handheld", "bag"]
proxies = ["derivative_phase_magnitude", "emd_zero_crossing_magnitude"]

lines = []
lines += [
    "# Phase3 cross-placement runner summary",
    "",
    f"- out: `{out}`",
    "",
    "## Phase2D",
]
for p in placements:
    s = out / f"phase2D_{p}" / "summary.md"
    if s.exists():
        lines.append(f"- {p}: `{s}`")

lines += [
    "",
    "## Phase3 learnability + refined anchors",
    "| placement | proxy | auc | f1@0.5 | ipi_slow | ipi_normal | ipi_fast | ipi_ok | template_corr_mean | results |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
]

for place in placements:
    for proxy in proxies:
        learn_dir = out / f"phase3_{place}" / f"learn__{proxy}"
        ref_dir = out / f"phase3_{place}" / f"refined__{proxy}"
        if not (learn_dir / "result.json").exists() or not (ref_dir / "refined_events_summary.csv").exists():
            continue
        r = json.loads((learn_dir / "result.json").read_text(encoding="utf-8"))
        slow, normal, fast, ipi_ok, corr = summarize_refined(ref_dir)
        lines.append(
            f"| {place} | {proxy} | {r['auc']:.3f} | {r['f1@0.5']:.3f} | {slow:.3f} | {normal:.3f} | {fast:.3f} | {ipi_ok} | {corr:.3f} | `{ref_dir}` |"
        )

lines += [
    "",
    "## Notes",
    "- If bag is missing, record bag data then rerun this script; it will auto-include it once `Raw Data.csv` exists.",
]

print("\n".join(lines))
PY

echo "[crossplacement] done: $OUT"
