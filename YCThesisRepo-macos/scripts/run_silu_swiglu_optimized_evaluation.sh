#!/usr/bin/env bash
set -euo pipefail

formal_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
formal_project_root="$(cd "$formal_script_dir/.." && pwd)"
formal_device="${1:-mps}"
formal_result_root="${2:-results/llama_silu_swiglu_eval_optimized_v1}"
formal_reference_root="results/llama_silu_swiglu_eval"
formal_reference_manifest="data/evaluation/accepted_llama_swiglu_reference_v1.json"
formal_family_root="canonical_experiments/llama2_7b_silu_evaluation_family"

cd "$formal_project_root"
source scripts/activate_project_cache.sh

case "$formal_result_root" in
  "$formal_reference_root"|"$formal_reference_root"/*)
    echo "candidate output must be separate from the accepted reference" >&2
    exit 2
    ;;
esac

.venv/bin/python python_pipeline/formal/evaluate_llama_swiglu.py \
  --manifest data/evaluation/wikitext2_test_manifest.json \
  --model meta-llama/Llama-2-7b-hf \
  --device "$formal_device" \
  --config "$formal_family_root/budget512_packed4/config.macos.json" \
  --config "$formal_family_root/budget8192_packed4/config.macos.json" \
  --config "$formal_family_root/budget32768_packed4/config.macos.json" \
  --output-dir "$formal_result_root/wikitext2" \
  --workers 8 \
  --activation-path model \
  --formal \
  --accepted-reference "$formal_reference_manifest"

.venv/bin/python python_pipeline/formal/evaluate_llama_swiglu.py \
  --manifest data/evaluation/lambada_validation_1000_manifest.json \
  --model meta-llama/Llama-2-7b-hf \
  --device "$formal_device" \
  --config "$formal_family_root/budget512_packed4/config.macos.json" \
  --config "$formal_family_root/budget8192_packed4/config.macos.json" \
  --config "$formal_family_root/budget32768_packed4/config.macos.json" \
  --output-dir "$formal_result_root/lambada1000" \
  --workers 8 \
  --activation-path model \
  --formal \
  --accepted-reference "$formal_reference_manifest"

.venv/bin/python \
  python_pipeline/formal/assemble_silu_swiglu_result_bundle.py \
  --output-root "$formal_result_root" \
  --wikitext-dir "$formal_result_root/wikitext2" \
  --lambada-dir "$formal_result_root/lambada1000" \
  --domain-scan "$formal_reference_root/domain_scan.json" \
  --family "$formal_family_root/evaluation_family.json" \
  --proof-matrix "$formal_reference_root/proof_matrix.json"

.venv/bin/python - "$formal_result_root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
corpora = {}
total_seconds = 0.0
for corpus in ("wikitext2", "lambada1000"):
    invariance = json.loads(
        (root / corpus / "invariance_report.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (root / corpus / "summary.json").read_text(encoding="utf-8")
    )
    seconds = float(summary["execution"]["wall_time_seconds"])
    total_seconds += seconds
    corpora[corpus] = {
        "invariance_passed": bool(invariance["passed"]),
        "wall_time_seconds": seconds,
    }
report = {
    "schema_version": "formal-evaluation-acceptance-v1",
    "research_result_invariance_passed": all(
        item["invariance_passed"] for item in corpora.values()
    ),
    "wall_time_seconds": total_seconds,
    "wall_time_target_seconds": 7200.0,
    "wall_time_target_passed": total_seconds <= 7200.0,
    "corpora": corpora,
}
(root / "formal_acceptance.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(json.dumps(report, indent=2, ensure_ascii=False))
if not report["research_result_invariance_passed"]:
    raise SystemExit("Formal Invariance Gate failed")
if not report["wall_time_target_passed"]:
    raise SystemExit("Formal evaluation exceeded 7,200 seconds")
PY

unset formal_device
unset formal_family_root
unset formal_project_root
unset formal_reference_manifest
unset formal_reference_root
unset formal_result_root
unset formal_script_dir
