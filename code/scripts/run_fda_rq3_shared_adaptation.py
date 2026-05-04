#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "code" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

import numpy as np  # noqa: E402

from run_fda_rq1_rq3_pilot import (  # noqa: E402
    DEFAULT_SEED,
    RECORD_METRIC_FIELDS,
    SCENARIO_METRIC_FIELDS,
    ModelState,
    RecordData,
    _aggregate_scenario_metrics,
    _fit_logreg,
    _read_csv_dicts,
    _rq1_reference_for_rq3,
    _safe_mean,
    _write_csv,
)
from run_fda_rq2_shared_backbone import (  # noqa: E402
    TorchTrainState,
    _encode_sequences,
    _evaluate_neural_rows,
    _predict_neural_record,
    _require_torch,
    _sequence_training_arrays,
    _train_neural_model,
)


DEFAULT_MANIFEST = REPO_ROOT / "results" / "fda_splits" / "rq1_rq3_pilot" / "split_manifest.csv"
DEFAULT_RQ1_GAP_CSV = REPO_ROOT / "results" / "fda_experiments" / "rq1_rq3_pilot" / "rq1_generalization_gap.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "fda_experiments" / "rq3_shared_adaptation"

MAIN_SCENARIOS = [
    f"rq3_placement_back_to_thigh_k{k}" for k in (2, 4, 8)
] + [
    f"rq3_placement_thigh_to_back_k{k}" for k in (2, 4, 8)
] + [
    f"rq3_user_placement_back_to_thigh_k{k}" for k in (2, 4, 8)
] + [
    f"rq3_user_placement_thigh_to_back_k{k}" for k in (2, 4, 8)
]

DIAGNOSTIC_SCENARIOS = [
    f"rq3_user_back_k{k}" for k in (2, 4, 8)
] + [
    f"rq3_user_thigh_k{k}" for k in (2, 4, 8)
]

MODEL_VARIANTS = [
    "source_only_sequence",
    "target_only_fewshot",
    "naive_finetune",
    "frozen_backbone_head_adapt",
    "proposed_adapter",
    "oracle_target_supervised",
]

RQ3_GAIN_FIELDS = [
    "scenario_id",
    "support_k",
    "model_variant",
    "source_only_timing_mae_sec",
    "adapted_timing_mae_sec",
    "adaptation_gain_sec",
    "rq1_reference_scenario_id",
    "rq1_generalization_gap_sec",
    "recovery_ratio",
    "event_f1_delta",
    "interpretation",
]

STABILITY_FIELDS = [
    "scenario_family",
    "support_k",
    "model_variant",
    "n_seeds",
    "timing_mae_mean_sec",
    "timing_mae_std_sec",
    "event_f1_mean",
    "event_f1_std",
    "adaptation_gain_mean_sec",
    "adaptation_gain_std_sec",
    "recovery_ratio_mean",
    "recovery_ratio_std",
]

LEAKAGE_FIELDS = [
    "scenario_id",
    "train_sessions",
    "support_sessions",
    "query_sessions",
    "train_support_overlap",
    "train_query_overlap",
    "support_query_overlap",
    "status",
]


@dataclass(frozen=True)
class AdapterState:
    backbone: TorchTrainState
    adapter: Any
    device: Any


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _limit_rows_by_role(rows: Sequence[Dict[str, str]], max_records_per_role: int) -> List[Dict[str, str]]:
    if max_records_per_role <= 0:
        return list(rows)
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scenario_id"], row["role"])].append(row)
    out: List[Dict[str, str]] = []
    for key in sorted(grouped):
        out.extend(grouped[key][: int(max_records_per_role)])
    return out


def _support_args(args: argparse.Namespace) -> argparse.Namespace:
    out = copy.copy(args)
    out.max_train_samples = int(args.max_support_samples)
    out.neural_epochs = int(args.support_neural_epochs)
    out.neural_lr = float(args.support_neural_lr)
    return out


def _clone_state(state: TorchTrainState) -> TorchTrainState:
    return TorchTrainState(
        model=copy.deepcopy(state.model),
        device=state.device,
        base_mu=state.base_mu.copy(),
        base_sd=state.base_sd.copy(),
        window_radius=state.window_radius,
        rep_head=copy.deepcopy(state.rep_head),
        representation_kind=state.representation_kind,
        architecture=state.architecture,
        sequence_len_samples=state.sequence_len_samples,
        sequence_stride_samples=state.sequence_stride_samples,
    )


def _support_sequence_arrays(
    rows: Sequence[Dict[str, str]],
    state: TorchTrainState,
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[np.ndarray, np.ndarray]:
    tmp_args = _support_args(args)
    x, y, _placement_y, _subject_y, _placement_map, _subject_map = _sequence_training_arrays(
        rows,
        args=tmp_args,
        rng=rng,
        cache=cache,
        base_mu=state.base_mu,
        base_sd=state.base_sd,
        seq_len=int(state.sequence_len_samples),
        seq_stride=int(state.sequence_stride_samples),
    )
    return x.astype(np.float32), y.astype(np.float32)


def _fine_tune_sequence_state(
    state: TorchTrainState,
    rows: Sequence[Dict[str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> TorchTrainState:
    torch, _nn, F = _require_torch()
    tuned = _clone_state(state)
    tuned.model.to(tuned.device)
    tuned.model.train()
    x, y = _support_sequence_arrays(rows, tuned, args, rng, cache)
    xt = torch.from_numpy(x).to(tuned.device)
    yt = torch.from_numpy(y).to(tuned.device)
    pos_rate = float(np.mean(y)) if y.size else 0.0
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-6)], dtype=torch.float32, device=tuned.device)
    opt = torch.optim.Adam(
        tuned.model.parameters(),
        lr=float(args.support_neural_lr),
        weight_decay=float(args.neural_weight_decay),
    )
    idx = np.arange(len(y))
    for _epoch in range(int(args.support_neural_epochs)):
        rng.shuffle(idx)
        for start in range(0, len(idx), int(args.neural_batch_size)):
            j_np = idx[start : start + int(args.neural_batch_size)]
            j = torch.as_tensor(j_np, dtype=torch.long, device=tuned.device)
            logits, _pl, _sl, _z = tuned.model(xt[j], grl_lambda=0.0)
            loss = F.binary_cross_entropy_with_logits(logits, yt[j], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return tuned


def _sequence_representations(
    state: TorchTrainState,
    rows: Sequence[Dict[str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> Tuple[np.ndarray, np.ndarray]:
    if state.rep_head is None:
        raise ValueError("Frozen-head adaptation requires a source representation head")
    torch, _nn, _F = _require_torch()
    x, y = _support_sequence_arrays(rows, state, args, rng, cache)
    z_seq = _encode_sequences(state.model, torch, state.device, x, int(args.neural_eval_batch_size))
    z = np.transpose(z_seq, (0, 2, 1)).reshape(-1, z_seq.shape[1]).astype(float)
    yy = y.reshape(-1).astype(float)
    return z, yy


def _adapt_frozen_head(
    state: TorchTrainState,
    rows: Sequence[Dict[str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> TorchTrainState:
    if state.rep_head is None:
        raise ValueError("Frozen-head adaptation requires a source representation head")
    adapted = _clone_state(state)
    z, y = _sequence_representations(adapted, rows, args, rng, cache)
    z_std = (z - adapted.rep_head.mu) / adapted.rep_head.sd
    w, b = _fit_logreg(
        z_std,
        y,
        lr=float(args.adapt_lr),
        l2=float(args.l2),
        epochs=int(args.adapt_epochs),
        batch_size=int(args.batch_size),
        seed=int(args.seed) + 211,
        init_w=adapted.rep_head.w,
        init_b=adapted.rep_head.b,
    )
    adapted = TorchTrainState(
        model=adapted.model,
        device=adapted.device,
        base_mu=adapted.base_mu,
        base_sd=adapted.base_sd,
        window_radius=adapted.window_radius,
        rep_head=ModelState(w=w, b=b, mu=adapted.rep_head.mu, sd=adapted.rep_head.sd),
        representation_kind=adapted.representation_kind,
        architecture=adapted.architecture,
        sequence_len_samples=adapted.sequence_len_samples,
        sequence_stride_samples=adapted.sequence_stride_samples,
    )
    return adapted


def _train_adapter(
    state: TorchTrainState,
    rows: Sequence[Dict[str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
    cache: Dict[Tuple[str, str], RecordData],
) -> AdapterState:
    torch, nn, F = _require_torch()
    if state.architecture != "sequence_tcn":
        raise ValueError("The proposed adapter is implemented for sequence_tcn backbones")
    backbone = _clone_state(state)
    backbone.model.to(backbone.device)
    backbone.model.eval()
    for p in backbone.model.parameters():
        p.requires_grad = False

    z_dim = int(args.representation_dim)

    class RQ3Adapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = max(4, int(args.adapter_hidden_channels))
            self.net = nn.Sequential(
                nn.Conv1d(z_dim, hidden, kernel_size=1),
                nn.ReLU(),
                nn.Conv1d(hidden, z_dim, kernel_size=1),
                nn.ReLU(),
            )
            self.event_head = nn.Conv1d(z_dim, 1, kernel_size=1)

        def forward(self, z: Any) -> Any:
            return self.event_head(self.net(z)).squeeze(1)

    adapter = RQ3Adapter().to(backbone.device)
    x, y = _support_sequence_arrays(rows, backbone, args, rng, cache)
    xt = torch.from_numpy(x).to(backbone.device)
    yt = torch.from_numpy(y).to(backbone.device)
    pos_rate = float(np.mean(y)) if y.size else 0.0
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-6)], dtype=torch.float32, device=backbone.device)
    opt = torch.optim.Adam(adapter.parameters(), lr=float(args.adapter_lr), weight_decay=float(args.neural_weight_decay))
    idx = np.arange(len(y))
    adapter.train()
    for _epoch in range(int(args.adapter_epochs)):
        rng.shuffle(idx)
        for start in range(0, len(idx), int(args.neural_batch_size)):
            j_np = idx[start : start + int(args.neural_batch_size)]
            j = torch.as_tensor(j_np, dtype=torch.long, device=backbone.device)
            with torch.no_grad():
                z = backbone.model.encode(xt[j])
            logits = adapter(z)
            loss = F.binary_cross_entropy_with_logits(logits, yt[j], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return AdapterState(backbone=backbone, adapter=adapter, device=backbone.device)


def _evaluate_adapter_rows(
    rows: Sequence[Dict[str, str]],
    state: AdapterState,
    *,
    model_variant: str,
    eval_role: str,
    args: argparse.Namespace,
    cache: Dict[Tuple[str, str], RecordData],
) -> List[Dict[str, Any]]:
    torch, _nn, _F = _require_torch()
    out: List[Dict[str, Any]] = []
    state.adapter.eval()
    for row in rows:
        rec, y, _source_p = _predict_neural_record(row, state.backbone, args, cache)
        x = ((rec.base_features.astype(float) - state.backbone.base_mu) / state.backbone.base_sd).astype(np.float32)
        x = np.transpose(x[None, :, :], (0, 2, 1))
        with torch.no_grad():
            xb = torch.from_numpy(x).to(state.device)
            z = state.backbone.model.encode(xb)
            logits = state.adapter(z)
            p = torch.sigmoid(logits[0]).detach().cpu().numpy().astype(float)
        rec_state = _record_metrics_from_probs(row, rec, y, p, model_variant, eval_role, args)
        out.append(rec_state)
    return out


def _record_metrics_from_probs(
    row: Dict[str, str],
    rec: RecordData,
    y: np.ndarray,
    p: np.ndarray,
    model_variant: str,
    eval_role: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    from run_fda_rq1_rq3_pilot import (
        _abs_diff,
        _match_events,
        _pick_events,
        _precision_recall_f1,
        _roc_auc,
        _sample_f1,
        _temporal_stats,
    )

    pred_idx = _pick_events(rec.t, p, rec.sampling_rate_hz, float(args.min_sep_sec), float(args.peak_threshold))
    pred_times = rec.t[pred_idx]
    errors, fp, fn = _match_events(pred_times, rec.event_times, float(args.match_tol_sec))
    tp = int(errors.size)
    precision, recall, event_f1 = _precision_recall_f1(tp, fp, fn)
    ref_temporal = _temporal_stats(rec.event_times)
    pred_temporal = _temporal_stats(pred_times)
    return {
        "scenario_id": row["scenario_id"],
        "rq": row["rq"],
        "model_variant": model_variant,
        "eval_role": eval_role,
        "record_id": row["record_id"],
        "subject_id": row["subject_id"],
        "session_id": row["session_id"],
        "phone": row["phone"],
        "placement": row["placement"],
        "orientation_deg": row["orientation_deg"],
        "task": row["task"],
        "support_k": row.get("support_k", ""),
        "n_samples": int(len(y)),
        "n_ref_events": int(len(rec.event_times)),
        "n_pred_events": int(len(pred_times)),
        "sample_auc": _roc_auc(y, p),
        "sample_f1": _sample_f1(y, p, threshold=float(args.sample_threshold)),
        "event_tp": tp,
        "event_fp": int(fp),
        "event_fn": int(fn),
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": event_f1,
        "timing_mae_sec": float(np.mean(errors)) if errors.size else float("nan"),
        "timing_rmse_sec": float(np.sqrt(np.mean(errors**2))) if errors.size else float("nan"),
        "step_time_ref_sec": ref_temporal["step_time_sec"],
        "step_time_pred_sec": pred_temporal["step_time_sec"],
        "step_time_abs_error_sec": _abs_diff(pred_temporal["step_time_sec"], ref_temporal["step_time_sec"]),
        "stride_time_ref_sec": ref_temporal["stride_time_sec"],
        "stride_time_pred_sec": pred_temporal["stride_time_sec"],
        "stride_time_abs_error_sec": _abs_diff(pred_temporal["stride_time_sec"], ref_temporal["stride_time_sec"]),
        "cadence_ref_spm": ref_temporal["cadence_spm"],
        "cadence_pred_spm": pred_temporal["cadence_spm"],
        "cadence_abs_error_spm": _abs_diff(pred_temporal["cadence_spm"], ref_temporal["cadence_spm"]),
    }


def _load_rq1_gaps(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    rows = _read_csv_dicts(path)
    return {str(r["scenario_id"]): float(r["generalization_gap_sec"]) for r in rows}


def _build_gain_rows(
    scenario_rows: Sequence[Dict[str, Any]],
    rq1_gaps: Dict[str, float],
    selected_variants: Sequence[str],
) -> List[Dict[str, Any]]:
    metrics = {
        (str(r["scenario_id"]), str(r["model_variant"])): r
        for r in scenario_rows
        if str(r["rq"]) == "RQ3" and str(r["eval_role"]) == "query"
    }
    out: List[Dict[str, Any]] = []
    scenario_ids = sorted({sid for sid, _variant in metrics})
    for scenario_id in scenario_ids:
        source = metrics.get((scenario_id, "source_only_sequence"))
        source_mae = float(source["timing_mae_sec"]) if source is not None else float("nan")
        source_f1 = float(source["event_f1"]) if source is not None else float("nan")
        ref_id = _rq1_reference_for_rq3(scenario_id)
        gap = rq1_gaps.get(ref_id, float("nan"))
        support_k = ""
        for (sid, _variant), row in metrics.items():
            if sid == scenario_id and row.get("support_k", ""):
                support_k = str(row.get("support_k", ""))
                break
        for variant in selected_variants:
            if variant == "source_only_sequence":
                continue
            row = metrics.get((scenario_id, variant))
            adapted_mae = float(row["timing_mae_sec"]) if row is not None else float("nan")
            adapted_f1 = float(row["event_f1"]) if row is not None else float("nan")
            gain = source_mae - adapted_mae if np.isfinite(source_mae) and np.isfinite(adapted_mae) else float("nan")
            recovery = gain / gap if np.isfinite(gain) and np.isfinite(gap) and abs(gap) > 1e-12 else float("nan")
            f1_delta = adapted_f1 - source_f1 if np.isfinite(adapted_f1) and np.isfinite(source_f1) else float("nan")
            if variant == "oracle_target_supervised":
                interp = "oracle upper bound, not ranked as the proposed method"
            elif np.isfinite(gain) and gain > 0 and np.isfinite(f1_delta) and f1_delta >= -0.05:
                interp = "adaptation improves timing without a large event-F1 collapse"
            elif np.isfinite(gain) and gain > 0:
                interp = "timing improves but event-F1 should be checked"
            elif np.isfinite(gain):
                interp = "adaptation does not improve timing MAE"
            else:
                interp = "source-only or adapted metric missing"
            out.append(
                {
                    "scenario_id": scenario_id,
                    "support_k": support_k,
                    "model_variant": variant,
                    "source_only_timing_mae_sec": source_mae,
                    "adapted_timing_mae_sec": adapted_mae,
                    "adaptation_gain_sec": gain,
                    "rq1_reference_scenario_id": ref_id,
                    "rq1_generalization_gap_sec": gap,
                    "recovery_ratio": recovery,
                    "event_f1_delta": f1_delta,
                    "interpretation": interp,
                }
            )
    return out


def _family_and_k(scenario_id: str) -> Tuple[str, str]:
    for suffix in ("_k2", "_k4", "_k8"):
        if scenario_id.endswith(suffix):
            return scenario_id[: -len(suffix)], suffix[2:]
    return scenario_id, ""


def _build_stability_rows(
    gain_rows_by_seed: Sequence[Sequence[Dict[str, Any]]],
    scenario_rows_by_seed: Sequence[Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    f1_by_key: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    for rows in scenario_rows_by_seed:
        for row in rows:
            family, k = _family_and_k(str(row["scenario_id"]))
            f1_by_key[(family, k, str(row["model_variant"]))].append(float(row["event_f1"]))

    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rows in gain_rows_by_seed:
        for row in rows:
            family, k = _family_and_k(str(row["scenario_id"]))
            grouped[(family, k, str(row["model_variant"]))].append(row)
    out: List[Dict[str, Any]] = []
    for (family, k, variant), rows in sorted(grouped.items()):
        f1_vals = f1_by_key.get((family, k, variant), [])
        out.append(
            {
                "scenario_family": family,
                "support_k": k,
                "model_variant": variant,
                "n_seeds": int(len(rows)),
                "timing_mae_mean_sec": _safe_mean(float(r["adapted_timing_mae_sec"]) for r in rows),
                "timing_mae_std_sec": float(np.nanstd([float(r["adapted_timing_mae_sec"]) for r in rows])),
                "event_f1_mean": _safe_mean(f1_vals),
                "event_f1_std": float(np.nanstd(f1_vals)) if f1_vals else float("nan"),
                "adaptation_gain_mean_sec": _safe_mean(float(r["adaptation_gain_sec"]) for r in rows),
                "adaptation_gain_std_sec": float(np.nanstd([float(r["adaptation_gain_sec"]) for r in rows])),
                "recovery_ratio_mean": _safe_mean(float(r["recovery_ratio"]) for r in rows),
                "recovery_ratio_std": float(np.nanstd([float(r["recovery_ratio"]) for r in rows])),
            }
        )
    return out


def _leakage_rows(by_scenario: Dict[str, List[Dict[str, str]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for scenario_id, rows in sorted(by_scenario.items()):
        role_sessions: Dict[str, set[str]] = defaultdict(set)
        for row in rows:
            role_sessions[row["role"]].add(str(row["session_id"]))
        train_support = role_sessions["train"] & role_sessions["support"]
        train_query = role_sessions["train"] & role_sessions["query"]
        support_query = role_sessions["support"] & role_sessions["query"]
        ok = not train_support and not train_query and not support_query
        out.append(
            {
                "scenario_id": scenario_id,
                "train_sessions": len(role_sessions["train"]),
                "support_sessions": len(role_sessions["support"]),
                "query_sessions": len(role_sessions["query"]),
                "train_support_overlap": len(train_support),
                "train_query_overlap": len(train_query),
                "support_query_overlap": len(support_query),
                "status": "ok" if ok else "leakage_detected",
            }
        )
    return out


def _write_readme(
    out_dir: Path,
    args: argparse.Namespace,
    scenario_rows: Sequence[Dict[str, Any]],
    gain_rows: Sequence[Dict[str, Any]],
    leakage: Sequence[Dict[str, Any]],
) -> None:
    main_gain = [
        r
        for r in gain_rows
        if r["model_variant"] == "proposed_adapter" and np.isfinite(float(r["adaptation_gain_sec"]))
    ]
    positive = sum(1 for r in main_gain if float(r["adaptation_gain_sec"]) > 0)
    leakage_ok = sum(1 for r in leakage if r["status"] == "ok")
    lines = [
        "# RQ3 FDA Shared-Backbone Target Adaptation",
        "",
        "This runner implements the formal RQ3 experiment: sequence shared backbone plus small target-data adaptation.",
        "",
        "## Method",
        "",
        f"- event target: `{args.event}`",
        "- primary scenarios: cross-placement and cross-user + cross-placement",
        "- support sizes: `k=2/4/8` target records",
        f"- neural architecture: `{args.neural_architecture}`",
        f"- sequence length / stride sec: `{args.sequence_len_sec}` / `{args.sequence_stride_sec}`",
        f"- peak threshold / min separation sec: `{args.peak_threshold}` / `{args.min_sep_sec}`",
        "- `source_only_sequence`: domain-invariant frozen sequence backbone without target support data",
        "- `target_only_fewshot`: sequence model trained only from target support records",
        "- `naive_finetune`: source sequence model fine-tuned directly on support records",
        "- `frozen_backbone_head_adapt`: supervised frozen backbone with target-adapted event head",
        "- `proposed_adapter`: domain-invariant frozen backbone with a small target-trained adapter",
        "- `oracle_target_supervised`: upper bound using train + support + query labels; do not rank it as a deployable method",
        "",
        "## Outputs",
        "",
        f"- `{out_dir / 'scenario_metrics.csv'}`",
        f"- `{out_dir / 'scenario_metrics_by_seed.csv'}`",
        f"- `{out_dir / 'record_metrics.csv'}`",
        f"- `{out_dir / 'rq3_adaptation_gain.csv'}`",
        f"- `{out_dir / 'rq3_leakage_check.csv'}`",
        f"- `{out_dir / 'rq3_seed_stability.csv'}`",
        "",
        "## Quick Reading",
        "",
        f"- scenario metric rows: `{len(scenario_rows)}`",
        f"- proposed adapter positive adaptation gain: `{positive}` / `{len(main_gain)}`",
        f"- leakage checks passed: `{leakage_ok}` / `{len(leakage)}`",
        "",
        "Positive adaptation gain means the model reduced held-out query timing MAE relative to source-only sequence evaluation. Recovery ratio should be read against the RQ1 generalization gap; if the gap is non-positive or missing, recovery ratio is diagnostic only.",
        "",
        "## Command",
        "",
        "```bash",
        " ".join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the formal FDA RQ3 shared-backbone target-adaptation experiment.")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--rq1-gap-csv", default=str(DEFAULT_RQ1_GAP_CSV))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--scenario", action="append", default=[], help="Scenario id to run. Repeatable. Default: 12 main RQ3 scenarios.")
    p.add_argument("--include-diagnostic-user-only", action="store_true")
    p.add_argument("--model-variant", action="append", choices=MODEL_VARIANTS, default=[], help="Model variant to run. Repeatable. Default: all variants.")
    p.add_argument("--seed", action="append", type=int, default=[], help="Seed to run. Repeatable. Default: DEFAULT_SEED.")
    p.add_argument("--event", choices=["ic", "to"], default="ic")
    p.add_argument("--feature-offsets-sec", default="-0.20,-0.10,0.0,0.10,0.20")
    p.add_argument("--label-tol-sec", type=float, default=0.05)
    p.add_argument("--match-tol-sec", type=float, default=0.15)
    p.add_argument("--min-sep-sec", type=float, default=0.30)
    p.add_argument("--sample-threshold", type=float, default=0.5)
    p.add_argument("--peak-threshold", type=float, default=0.40)
    p.add_argument("--neg-per-pos", type=int, default=4)
    p.add_argument("--max-train-samples", type=int, default=40000)
    p.add_argument("--max-support-samples", type=int, default=12000)
    p.add_argument("--max-records-per-role", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--adapt-epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--adapt-lr", type=float, default=0.04)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--neural-epochs", type=int, default=12)
    p.add_argument("--support-neural-epochs", type=int, default=4)
    p.add_argument("--neural-lr", type=float, default=1e-3)
    p.add_argument("--support-neural-lr", type=float, default=5e-4)
    p.add_argument("--neural-weight-decay", type=float, default=1e-4)
    p.add_argument("--neural-batch-size", type=int, default=512)
    p.add_argument("--neural-eval-batch-size", type=int, default=2048)
    p.add_argument("--neural-half-window-sec", type=float, default=0.25)
    p.add_argument("--neural-architecture", choices=["sequence_tcn"], default="sequence_tcn")
    p.add_argument("--sequence-len-sec", type=float, default=2.0)
    p.add_argument("--sequence-stride-sec", type=float, default=0.5)
    p.add_argument("--domain-target", choices=["placement", "subject", "both"], default="placement")
    p.add_argument("--hidden-channels", type=int, default=32)
    p.add_argument("--representation-dim", type=int, default=32)
    p.add_argument("--domain-lambda", type=float, default=0.25)
    p.add_argument("--domain-loss-weight", type=float, default=0.05)
    p.add_argument("--max-rep-head-samples", type=int, default=200000)
    p.add_argument("--adapter-hidden-channels", type=int, default=16)
    p.add_argument("--adapter-epochs", type=int, default=8)
    p.add_argument("--adapter-lr", type=float, default=1e-3)
    p.add_argument("--device", default="mps")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = Path(str(args.manifest)).expanduser().resolve()
    out_dir = Path(str(args.output_dir)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv_dicts(manifest)
    wanted_scenarios = {str(s) for s in args.scenario if str(s).strip()}
    if not wanted_scenarios:
        wanted_scenarios = set(MAIN_SCENARIOS)
        if bool(args.include_diagnostic_user_only):
            wanted_scenarios.update(DIAGNOSTIC_SCENARIOS)
    rows = [r for r in rows if r["rq"] == "RQ3" and r["scenario_id"] in wanted_scenarios]
    rows = _limit_rows_by_role(rows, int(args.max_records_per_role))
    if not rows:
        raise ValueError("No RQ3 manifest rows selected")

    selected_variants = [str(v) for v in args.model_variant if str(v).strip()] or MODEL_VARIANTS
    seeds = [int(s) for s in args.seed] or [DEFAULT_SEED]
    rq1_gaps = _load_rq1_gaps(Path(str(args.rq1_gap_csv)).expanduser().resolve())
    _require_torch()

    by_scenario: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario_id"]].append(row)

    leakage = _leakage_rows(by_scenario)
    if any(r["status"] != "ok" for r in leakage):
        bad = [r["scenario_id"] for r in leakage if r["status"] != "ok"]
        raise ValueError(f"Session leakage detected: {bad}")

    all_record_rows: List[Dict[str, Any]] = []
    all_gain_rows_by_seed: List[List[Dict[str, Any]]] = []
    all_scenario_rows_by_seed: List[List[Dict[str, Any]]] = []

    for seed in seeds:
        seed_args = copy.copy(args)
        seed_args.seed = int(seed)
        rng = np.random.default_rng(int(seed))
        cache: Dict[Tuple[str, str], RecordData] = {}
        seed_record_rows: List[Dict[str, Any]] = []
        for scenario_id in sorted(by_scenario):
            scenario_rows = by_scenario[scenario_id]
            roles: Dict[str, List[Dict[str, str]]] = defaultdict(list)
            for row in scenario_rows:
                roles[row["role"]].append(row)
            if not roles.get("train") or not roles.get("support") or not roles.get("query"):
                raise ValueError(f"{scenario_id} must have train/support/query rows")
            print(
                f"[{_now_tag()}] seed={seed} {scenario_id}: "
                f"train={len(roles['train'])} support={len(roles['support'])} query={len(roles['query'])}"
            )

            source_domain = _train_neural_model(
                roles["train"],
                model_variant="shared_backbone_sequence_domain_invariant",
                args=seed_args,
                rng=rng,
                cache=cache,
            )
            source_plain = None
            source_supervised = None

            if "source_only_sequence" in selected_variants:
                seed_record_rows.extend(
                    _evaluate_neural_rows(
                        roles["query"],
                        source_domain,
                        model_variant="source_only_sequence",
                        eval_role="query",
                        args=seed_args,
                        cache=cache,
                    )
                )

            if "target_only_fewshot" in selected_variants:
                target_state = _train_neural_model(
                    roles["support"],
                    model_variant="pooled_neural_sequence",
                    args=_support_args(seed_args),
                    rng=rng,
                    cache=cache,
                )
                seed_record_rows.extend(
                    _evaluate_neural_rows(
                        roles["query"],
                        target_state,
                        model_variant="target_only_fewshot",
                        eval_role="query",
                        args=seed_args,
                        cache=cache,
                    )
                )

            if "naive_finetune" in selected_variants:
                source_plain = source_plain or _train_neural_model(
                    roles["train"],
                    model_variant="pooled_neural_sequence",
                    args=seed_args,
                    rng=rng,
                    cache=cache,
                )
                tuned = _fine_tune_sequence_state(source_plain, roles["support"], seed_args, rng, cache)
                seed_record_rows.extend(
                    _evaluate_neural_rows(
                        roles["query"],
                        tuned,
                        model_variant="naive_finetune",
                        eval_role="query",
                        args=seed_args,
                        cache=cache,
                    )
                )

            if "frozen_backbone_head_adapt" in selected_variants:
                source_supervised = source_supervised or _train_neural_model(
                    roles["train"],
                    model_variant="shared_backbone_sequence_supervised",
                    args=seed_args,
                    rng=rng,
                    cache=cache,
                )
                head_adapted = _adapt_frozen_head(source_supervised, roles["support"], seed_args, rng, cache)
                seed_record_rows.extend(
                    _evaluate_neural_rows(
                        roles["query"],
                        head_adapted,
                        model_variant="frozen_backbone_head_adapt",
                        eval_role="query",
                        args=seed_args,
                        cache=cache,
                    )
                )

            if "proposed_adapter" in selected_variants:
                adapter_state = _train_adapter(source_domain, roles["support"], seed_args, rng, cache)
                seed_record_rows.extend(
                    _evaluate_adapter_rows(
                        roles["query"],
                        adapter_state,
                        model_variant="proposed_adapter",
                        eval_role="query",
                        args=seed_args,
                        cache=cache,
                    )
                )

            if "oracle_target_supervised" in selected_variants:
                oracle = _train_neural_model(
                    [*roles["train"], *roles["support"], *roles["query"]],
                    model_variant="pooled_neural_sequence",
                    args=seed_args,
                    rng=rng,
                    cache=cache,
                )
                seed_record_rows.extend(
                    _evaluate_neural_rows(
                        roles["query"],
                        oracle,
                        model_variant="oracle_target_supervised",
                        eval_role="query",
                        args=seed_args,
                        cache=cache,
                    )
                )

        scenario_metric_rows = _aggregate_scenario_metrics(seed_record_rows)
        gain_rows = _build_gain_rows(scenario_metric_rows, rq1_gaps, selected_variants)
        for row in seed_record_rows:
            row["seed"] = int(seed)
        for row in scenario_metric_rows:
            row["seed"] = int(seed)
        for row in gain_rows:
            row["seed"] = int(seed)
        all_record_rows.extend(seed_record_rows)
        all_gain_rows_by_seed.append(gain_rows)
        all_scenario_rows_by_seed.append(scenario_metric_rows)

    all_scenario_rows = _aggregate_scenario_metrics(all_record_rows)
    all_gain_rows = [row for rows_for_seed in all_gain_rows_by_seed for row in rows_for_seed]
    stability_rows = _build_stability_rows(all_gain_rows_by_seed, all_scenario_rows_by_seed)
    scenario_rows_with_seed = [row for rows_for_seed in all_scenario_rows_by_seed for row in rows_for_seed]

    _write_csv(out_dir / "record_metrics.csv", [*RECORD_METRIC_FIELDS, "seed"], all_record_rows)
    _write_csv(out_dir / "scenario_metrics.csv", SCENARIO_METRIC_FIELDS, all_scenario_rows)
    _write_csv(out_dir / "scenario_metrics_by_seed.csv", [*SCENARIO_METRIC_FIELDS, "seed"], scenario_rows_with_seed)
    _write_csv(out_dir / "rq3_adaptation_gain.csv", [*RQ3_GAIN_FIELDS, "seed"], all_gain_rows)
    _write_csv(out_dir / "rq3_seed_stability.csv", STABILITY_FIELDS, stability_rows)
    _write_csv(out_dir / "rq3_leakage_check.csv", LEAKAGE_FIELDS, leakage)
    _write_readme(out_dir, args, all_scenario_rows, all_gain_rows, leakage)

    run_summary = {
        "manifest": str(manifest),
        "rq1_gap_csv": str(Path(str(args.rq1_gap_csv)).expanduser().resolve()),
        "output_dir": str(out_dir),
        "event": str(args.event),
        "selected_scenarios": sorted(by_scenario.keys()),
        "selected_model_variants": selected_variants,
        "seeds": seeds,
        "n_manifest_rows_selected": int(len(rows)),
        "n_record_metric_rows": int(len(all_record_rows)),
        "n_scenario_metric_rows": int(len(all_scenario_rows)),
        "n_rq3_gain_rows": int(len(all_gain_rows)),
        "n_stability_rows": int(len(stability_rows)),
        "n_leakage_rows": int(len(leakage)),
        "sequence_len_sec": float(args.sequence_len_sec),
        "sequence_stride_sec": float(args.sequence_stride_sec),
        "peak_threshold": float(args.peak_threshold),
        "min_sep_sec": float(args.min_sep_sec),
        "domain_loss_weight": float(args.domain_loss_weight),
        "domain_lambda": float(args.domain_lambda),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
