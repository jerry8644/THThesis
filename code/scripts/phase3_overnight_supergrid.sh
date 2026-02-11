#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOURS="${HOURS:-7}"
END_SEC=$((SECONDS + HOURS * 3600))

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_overnight_supergrid_${TAG}"
mkdir -p "$OUT"

log() {
  echo "[$(date +%F' '%T)] $*" | tee -a "$OUT/progress.log"
}

time_left() {
  echo $((END_SEC - SECONDS))
}

log "start out=$OUT hours=$HOURS"

log "[1/6] export event labels (main + backups + random)"
./.venv/bin/python scripts/phase3_prepare_event_labels.py \
  --output-dir "$OUT/event_labels" \
  --include-energy \
  --include-phase2d-backups \
  --include-random \
  --seed 0 \
  > "$OUT/01_prepare.log" 2>&1

log "[2/6] learnability sweep (logreg) -- keep running until time budget ends"
mkdir -p "$OUT/learnability"

PROXIES=(
  "derivative_phase_magnitude:magnitude"
  "emd_zero_crossing_magnitude:magnitude"
  "spectral_entropy_minima_magnitude:magnitude"
  "masked_pca_recon_minima_magnitude:magnitude"
  "highband_energy_peaks_axisx:axis:x"
  "energy_ratio_axisx:axis:x"
  "random_events_like_emd:magnitude"
  "random_events_like_highband:axis:x"
  "random_events_like_entropy:magnitude"
  "random_events_like_masked_pca:magnitude"
)

TOLS=("0.03" "0.05" "0.07")
WINS=("0.20" "0.30" "0.40")
L2S=("0.001" "0.01" "0.1")
SEEDS=("0" "1" "2" "3" "4")

run_learnability() {
  local proxy="$1"
  local signal="$2"
  local tol="$3"
  local win="$4"
  local l2="$5"
  local seed="$6"
  local run_dir="$OUT/learnability/${proxy}__tol${tol}__win${win}__l2${l2}__seed${seed}"
  if [[ -f "$run_dir/result.json" ]]; then
    return 0
  fi
  mkdir -p "$run_dir"
  ./.venv/bin/python scripts/phase3_learnability_logreg.py \
    --events-dir "$OUT/event_labels" \
    --proxy "$proxy" \
    --signal "$signal" \
    --label-tol-sec "$tol" \
    --half-window-sec "$win" \
    --l2 "$l2" \
    --epochs 200 \
    --seed "$seed" \
    --output-dir "$run_dir" \
    > "$run_dir/run.log" 2>&1 || true
}

count_done=0
for ps in "${PROXIES[@]}"; do
  proxy="${ps%%:*}"
  signal="${ps##*:}"
  for tol in "${TOLS[@]}"; do
    for win in "${WINS[@]}"; do
      for l2 in "${L2S[@]}"; do
        for seed in "${SEEDS[@]}"; do
          if [[ "$(time_left)" -le 0 ]]; then
            log "time budget reached during learnability sweep"
            break 5
          fi
          run_learnability "$proxy" "$signal" "$tol" "$win" "$l2" "$seed"
          count_done=$((count_done + 1))
          if ((count_done % 50 == 0)); then
            log "learnability progress: ${count_done} runs completed, time_left_sec=$(time_left)"
          fi
        done
      done
    done
  done
done

log "[3/6] build top-config shortlist for refinement"
./.venv/bin/python - <<'PY' > "$OUT/top_configs.json"
import json
from pathlib import Path

root = Path("results") / sorted([p.name for p in (Path("results").glob("phase3_overnight_supergrid_*"))])[-1]
learn = root / "learnability"

rows = []
for rj in learn.glob("*/result.json"):
    d = rj.parent.name
    parts = d.split("__")
    proxy = parts[0]
    cfg = {kv.split("tol")[0]: kv for kv in parts[1:]}
    # robust parse
    tol = [p for p in parts if p.startswith("tol")][0][3:]
    win = [p for p in parts if p.startswith("win")][0][3:]
    l2 = [p for p in parts if p.startswith("l2")][0][2:]
    seed = [p for p in parts if p.startswith("seed")][0][4:]
    r = json.loads(rj.read_text(encoding="utf-8"))
    rows.append(
        {
            "proxy": proxy,
            "signal": r.get("signal", ""),
            "tol": float(tol),
            "win": float(win),
            "l2": float(l2),
            "seed": int(seed),
            "auc_macro": float(r.get("auc_macro_dataset", float("nan"))),
            "auc": float(r.get("auc", float("nan"))),
            "f1_macro": float(r.get("f1_macro_dataset", float("nan"))),
            "f1": float(r.get("f1@0.5", float("nan"))),
            "path": str(rj.parent),
        }
    )

def top_for(proxy: str, k: int = 3):
    xs = [x for x in rows if x["proxy"] == proxy and x["auc_macro"] == x["auc_macro"]]
    xs.sort(key=lambda x: (x["auc_macro"], x["auc"], x["f1_macro"], x["f1"]), reverse=True)
    # dedup by (tol,win,l2)
    seen = set()
    out = []
    for x in xs:
        key = (x["tol"], x["win"], x["l2"])
        if key in seen:
            continue
        seen.add(key)
        out.append({k: x[k] for k in ["proxy", "signal", "tol", "win", "l2", "auc_macro", "path"]})
        if len(out) >= k:
            break
    return out

out = {
    "teacher_candidates": {
        "derivative_phase_magnitude": top_for("derivative_phase_magnitude", k=3),
        "emd_zero_crossing_magnitude": top_for("emd_zero_crossing_magnitude", k=3),
    },
    "notes": "Top configs chosen by auc_macro_dataset; used for refinement grid.",
}
print(json.dumps(out, indent=2))
PY

log "[4/6] refinement sweep (students + peak picking variants)"
mkdir -p "$OUT/refinement"

MIN_SEPS=("0.20" "0.30" "0.40" "0.50")
SMOOTHS=("0.00" "0.05")
THRS=("nan" "0.60")

refine_one() {
  local teacher="$1"
  local signal="$2"
  local tol="$3"
  local win="$4"
  local l2="$5"
  local minsep="$6"
  local smooth="$7"
  local thr="$8"
  local tag="${teacher}__tol${tol}__win${win}__l2${l2}__minsep${minsep}__smooth${smooth}__thr${thr}"
  local student_dir="$OUT/refinement/students/${teacher}__tol${tol}__win${win}__l2${l2}"
  local refined_dir="$OUT/refinement/refined/${tag}"
  local eval_dir="$OUT/refinement/eval/${tag}"

  if [[ "$(time_left)" -le 0 ]]; then
    return 1
  fi

  mkdir -p "$student_dir"
  if [[ ! -f "$student_dir/result.json" ]]; then
    log "train student teacher=$teacher tol=$tol win=$win l2=$l2"
    ./.venv/bin/python scripts/phase3_learnability_logreg.py \
      --events-dir "$OUT/event_labels" \
      --proxy "$teacher" \
      --signal "$signal" \
      --label-tol-sec "$tol" \
      --half-window-sec "$win" \
      --l2 "$l2" \
      --epochs 200 \
      --seed 0 \
      --output-dir "$student_dir" \
      > "$student_dir/train.log" 2>&1 || true
  fi

  mkdir -p "$refined_dir"
  if [[ ! -f "$refined_dir/refined_events_summary.csv" ]]; then
    log "apply student tag=$tag"
    ./.venv/bin/python scripts/phase3_refine_logreg_events.py \
      --model-dir "$student_dir" \
      --signal "$signal" \
      --half-window-sec "$win" \
      --min-sep-sec "$minsep" \
      --smooth-sec "$smooth" \
      --threshold "$thr" \
      --template-window-sec 0.30 \
      --output-dir "$refined_dir" \
      > "$refined_dir/apply.log" 2>&1 || true
  fi

  mkdir -p "$eval_dir"
  if [[ ! -f "$eval_dir/summary.md" ]]; then
    log "eval refined tag=$tag"
    ./.venv/bin/python scripts/phase3_refine_eval.py \
      --events-dir "$OUT/event_labels" \
      --teacher-proxy "$teacher" \
      --refined-dir "$refined_dir" \
      --signal "$signal" \
      --window-sec 0.30 \
      --rng-seed 0 \
      --output-dir "$eval_dir" \
      > "$eval_dir/eval.log" 2>&1 || true
  fi
  return 0
}

./.venv/bin/python - <<'PY' > "$OUT/_refine_queue.txt"
import json
from pathlib import Path

cfg = json.loads((Path("results") / sorted([p.name for p in Path("results").glob("phase3_overnight_supergrid_*")])[-1] / "top_configs.json").read_text(encoding="utf-8"))

items = []
for teacher, xs in cfg["teacher_candidates"].items():
    for x in xs:
        items.append((teacher, x["signal"], x["tol"], x["win"], x["l2"]))

for t in items:
    print("\t".join(map(str, t)))
PY

while IFS=$'\t' read -r teacher signal tol win l2; do
  for minsep in "${MIN_SEPS[@]}"; do
    for smooth in "${SMOOTHS[@]}"; do
      for thr in "${THRS[@]}"; do
        if [[ "$(time_left)" -le 0 ]]; then
          log "time budget reached during refinement sweep"
          break 4
        fi
        refine_one "$teacher" "$signal" "$tol" "$win" "$l2" "$minsep" "$smooth" "$thr" || true
      done
    done
  done
done < "$OUT/_refine_queue.txt"

log "[5/6] write index.md with key paths"
cat > "$OUT/index.md" <<EOF
# Phase3 Overnight Supergrid ($TAG)

- out: \`$OUT\`
- progress: \`$OUT/progress.log\`

## Learnability
- all runs: \`$OUT/learnability\`

## Top configs (for refinement)
- \`$OUT/top_configs.json\`

## Refinement
- students: \`$OUT/refinement/students\`
- refined outputs: \`$OUT/refinement/refined\`
- eval summaries: \`$OUT/refinement/eval\`
EOF

log "[6/6] done"
log "index=$OUT/index.md"
