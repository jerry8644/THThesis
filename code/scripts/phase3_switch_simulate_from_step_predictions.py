#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True)
class DetectorConfig:
    window_steps: int
    confirm_steps: int
    margin: float
    init_steps: int


def _rolling_mean_probs(P: np.ndarray, win: int) -> np.ndarray:
    win = int(max(1, win))
    if win == 1:
        return P.copy()
    out = np.zeros_like(P, dtype=float)
    c = np.cumsum(P, axis=0)
    for i in range(len(P)):
        j0 = max(0, i - win + 1)
        s = c[i] - (c[j0 - 1] if j0 > 0 else 0)
        out[i] = s / float(i - j0 + 1)
    return out


def _establish_state(Pm: np.ndarray, cfg: DetectorConfig) -> Tuple[int, int]:
    """
    Establish an initial placement state with the same margin/confirm logic used for switching.

    Returns (start_index, label_id) where start_index is the first index where the state is considered
    established. If we fail to establish a confident state, returns (-1, argmax(mean over init window)).
    """
    init = int(max(1, cfg.init_steps))
    init = min(init, len(Pm))

    best_id = -1
    stable = 0
    for i in range(init - 1, len(Pm)):
        order = np.argsort(Pm[i])[::-1]
        b = int(order[0])
        s = int(order[1]) if len(order) > 1 else b
        if float(Pm[i, b] - Pm[i, s]) < float(cfg.margin):
            best_id = -1
            stable = 0
            continue
        if b != best_id:
            best_id = b
            stable = 1
        else:
            stable += 1
        if stable >= int(cfg.confirm_steps):
            return i - int(cfg.confirm_steps) + 1, int(best_id)

    # Fallback: if never confident, use early-average argmax (legacy behavior)
    return -1, int(np.argmax(np.mean(Pm[:init], axis=0)))


def _detect_switch(pred_labels: np.ndarray, pred_probs: np.ndarray, cfg: DetectorConfig) -> Tuple[int, str]:
    """
    Returns (switch_index, new_label). switch_index is the first index where we declare a switch,
    or -1 if none. This is a simple hysteresis rule on rolling-average probabilities.
    """
    Pm = _rolling_mean_probs(pred_probs, cfg.window_steps)

    # Establish initial state robustly. A correction from "unknown / shaky early steps" should not count
    # as a switch; we only start switch detection after the state is established.
    t0, cur = _establish_state(Pm, cfg)
    init = int(max(1, min(cfg.init_steps, len(pred_labels))))
    start = int(max(init, (t0 + int(cfg.confirm_steps)) if t0 >= 0 else init))
    new_count = 0
    for i in range(start, len(pred_labels)):
        best = int(np.argmax(Pm[i]))
        if best == cur:
            new_count = 0
            continue
        # margin condition: best must beat current by margin
        if float(Pm[i, best] - Pm[i, cur]) < float(cfg.margin):
            new_count = 0
            continue
        new_count += 1
        if new_count >= int(cfg.confirm_steps):
            return i, str(best)
    return -1, ""


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate placement switch detection from per-step placement probabilities.")
    p.add_argument("--step-predictions", required=True, help="CSV from phase3_placement_classifier_logreg.py (test_step_predictions.csv)")
    p.add_argument("--window-steps", type=int, default=8, help="Rolling mean window (in steps).")
    p.add_argument("--confirm-steps", type=int, default=3, help="How many consecutive steps must favor new placement to declare switch.")
    p.add_argument("--margin", type=float, default=0.20, help="Probability margin over current placement required to count as evidence.")
    p.add_argument("--init-steps", type=int, default=20, help="Warmup steps used to establish initial placement state.")
    p.add_argument("--steps-per-side", type=int, default=80, help="How many steps to take from each side when synthesizing a switch stream.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_switch_sim_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    df = pd.read_csv(Path(args.step_predictions).expanduser())

    # Identify probability columns and label set
    prob_cols = [c for c in df.columns if c.startswith("p_")]
    if not prob_cols:
        raise ValueError("No p_* columns found in step-predictions CSV.")
    labels = [c.replace("p_", "") for c in prob_cols]
    label_to_id = {lab: i for i, lab in enumerate(labels)}

    rng = np.random.default_rng(int(args.seed))
    cfg = DetectorConfig(
        window_steps=int(args.window_steps),
        confirm_steps=int(args.confirm_steps),
        margin=float(args.margin),
        init_steps=int(args.init_steps),
    )
    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_switch_sim_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    # Group by (placement_true, speed, dataset)
    groups: Dict[Tuple[str, str, str], pd.DataFrame] = {}
    for (pl, sp, ds), g in df.groupby(["placement_true", "speed", "dataset"]):
        groups[(str(pl), str(sp), str(ds))] = g.sort_values("event_time_sec")

    placements = sorted(list(set(df["placement_true"].astype(str))))
    speeds = sorted(list(set(df["speed"].astype(str))))

    # Build synthetic switch streams for each pair of placements at same speed
    rows: List[Dict[str, Any]] = []
    for sp in speeds:
        # choose one dataset per placement for this speed
        per_pl = {pl: [k for k in groups.keys() if k[0] == pl and k[1] == sp] for pl in placements}
        for pl_a in placements:
            for pl_b in placements:
                if pl_a == pl_b:
                    continue
                if not per_pl.get(pl_a) or not per_pl.get(pl_b):
                    continue
                a_key = per_pl[pl_a][int(rng.integers(0, len(per_pl[pl_a])))]
                b_key = per_pl[pl_b][int(rng.integers(0, len(per_pl[pl_b])))]
                A = groups[a_key]
                B = groups[b_key]
                n = int(args.steps_per_side)
                if len(A) < n or len(B) < n:
                    continue
                A = A.iloc[:n]
                B = B.iloc[:n]
                stream = pd.concat([A, B], ignore_index=True)

                P = stream[prob_cols].to_numpy().astype(float)
                y_pred = np.argmax(P, axis=1)
                boundary = n
                sw_idx, _ = _detect_switch(y_pred, P, cfg)
                if sw_idx < 0:
                    delay = float("inf")
                    fp_before = False
                else:
                    fp_before = bool(sw_idx < boundary)
                    delay = int(sw_idx - boundary) if sw_idx >= boundary else float("inf")
                rows.append(
                    {
                        "speed": sp,
                        "from": pl_a,
                        "to": pl_b,
                        "dataset_from": a_key[2],
                        "dataset_to": b_key[2],
                        "boundary_step": boundary,
                        "detected_step": int(sw_idx) if sw_idx >= 0 else -1,
                        "false_positive_before_boundary": fp_before,
                        "delay_steps": delay,
                        "config_window_steps": cfg.window_steps,
                        "config_confirm_steps": cfg.confirm_steps,
                        "config_margin": cfg.margin,
                    }
                )

    sim = pd.DataFrame(rows)
    sim.to_csv(out_root / "switch_sim_results.csv", index=False)

    # Aggregate delay stats (finite only)
    finite = sim.replace([np.inf, -np.inf], np.nan)
    delay = finite["delay_steps"].dropna()
    fp = int(np.sum(sim["false_positive_before_boundary"].astype(bool)))
    tp = int(np.sum(sim["detected_step"].to_numpy().astype(int) >= 0))
    delay_stats = {
        "n_streams": int(len(sim)),
        "n_detected": tp,
        "n_false_positive_before_boundary": fp,
        "delay_mean_steps": float(np.mean(delay)) if len(delay) else float("nan"),
        "delay_p50_steps": float(np.quantile(delay, 0.5)) if len(delay) else float("nan"),
        "delay_p90_steps": float(np.quantile(delay, 0.9)) if len(delay) else float("nan"),
    }
    (out_root / "result.json").write_text(json.dumps(delay_stats, indent=2) + "\n", encoding="utf-8")

    lines: List[str] = []
    lines.append("# Phase3 placement switch simulation (synthetic)")
    lines.append("")
    lines.append("This is a quick synthetic test: we concatenate step sequences from two placements and see if a simple hysteresis rule detects the change.")
    lines.append("")
    lines.append(f"- step_predictions: `{Path(args.step_predictions).expanduser().resolve()}`")
    lines.append(f"- placements: `{', '.join(placements)}`")
    lines.append(f"- speeds: `{', '.join(speeds)}`")
    lines.append("")
    lines.append("## Detector config")
    lines.append(f"- window_steps: `{cfg.window_steps}`")
    lines.append(f"- confirm_steps: `{cfg.confirm_steps}`")
    lines.append(f"- margin: `{cfg.margin}`")
    lines.append(f"- init_steps: `{cfg.init_steps}`")
    lines.append(f"- steps_per_side: `{int(args.steps_per_side)}`")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- n_streams: `{delay_stats['n_streams']}`")
    lines.append(f"- n_detected: `{delay_stats['n_detected']}`")
    lines.append(f"- delay_mean_steps (finite only): `{delay_stats['delay_mean_steps']}`")
    lines.append(f"- delay_p50_steps: `{delay_stats['delay_p50_steps']}`")
    lines.append(f"- delay_p90_steps: `{delay_stats['delay_p90_steps']}`")
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- switch_sim_results: `{out_root / 'switch_sim_results.csv'}`")
    lines.append(f"- result: `{out_root / 'result.json'}`")
    lines.append("")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_root / "summary.md"))


if __name__ == "__main__":
    main()
