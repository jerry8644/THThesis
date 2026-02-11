#!/usr/bin/env python3
from __future__ import annotations

import json
import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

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


@dataclass(frozen=True)
class DetectorConfig:
    window_steps: int
    confirm_steps: int
    margin: float
    init_steps: int


# Ground truth for the 4 Task7 real-switch recordings.
EXPECTED = {
    "iphone_walk_switch_rp_to_hh_60_sec/Data 1": {"to": "handheld", "expected_sec": 20.0},
    "iphone_walk_switch_hh_to_rp_60_sec/Data 1": {"to": "right_pocket", "expected_sec": 35.0},
    "iphone_walk_switch_rp_to_bag_60_sec/Data 1": {"to": "bag", "expected_sec": 25.0},
    "iphone_walk_switch_bag_to_hh_60_sec/Data 1": {"to": "handheld", "expected_sec": 30.0},
}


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

    return -1, int(np.argmax(np.mean(Pm[:init], axis=0)))


def _detect_switch(pred_probs: np.ndarray, cfg: DetectorConfig) -> Tuple[int, int]:
    Pm = _rolling_mean_probs(pred_probs, cfg.window_steps)
    t0, cur = _establish_state(Pm, cfg)
    init = int(max(1, min(cfg.init_steps, len(Pm))))
    start = int(max(init, (t0 + int(cfg.confirm_steps)) if t0 >= 0 else init))
    new_count = 0
    for i in range(start, len(Pm)):
        best = int(np.argmax(Pm[i]))
        if best == cur:
            new_count = 0
            continue
        if float(Pm[i, best] - Pm[i, cur]) < float(cfg.margin):
            new_count = 0
            continue
        new_count += 1
        if new_count >= int(cfg.confirm_steps):
            return i, best
    return -1, -1


def _evaluate_real_switch(df: pd.DataFrame, cfg: DetectorConfig) -> Dict[str, float]:
    prob_cols = [c for c in df.columns if c.startswith("p_")]
    labels = [c.replace("p_", "") for c in prob_cols]

    rows: List[Dict[str, float | str | bool]] = []
    for ds, g in df.groupby("dataset"):
        if ds not in EXPECTED:
            continue
        g = g.sort_values("event_time_sec").reset_index(drop=True)
        P = g[prob_cols].to_numpy(dtype=float)
        sw_idx, sw_lab = _detect_switch(P, cfg)

        detected = bool(sw_idx >= 0)
        expected_to = EXPECTED[ds]["to"]
        expected_sec = float(EXPECTED[ds]["expected_sec"])
        detected_to = labels[int(sw_lab)] if sw_lab >= 0 else ""
        direction_correct = bool(detected and detected_to == expected_to)

        det_time = float(g.loc[int(sw_idx), "event_time_sec"]) if detected else float("nan")
        delay = float(det_time - expected_sec) if detected else float("nan")

        rows.append(
            {
                "dataset": ds,
                "expected_to": expected_to,
                "expected_sec": expected_sec,
                "detected": detected,
                "detected_to": detected_to,
                "direction_correct": direction_correct,
                "detected_switch_sec": det_time,
                "delay_sec": delay,
            }
        )

    eval_df = pd.DataFrame(rows)
    n = len(eval_df)
    n_detect = int(eval_df["detected"].sum()) if n else 0
    n_dir = int(eval_df["direction_correct"].sum()) if n else 0
    mean_abs_delay = float(eval_df.loc[eval_df["detected"], "delay_sec"].abs().mean()) if n_detect else float("nan")
    return {
        "switch_detected_rate": float(n_detect / n) if n else float("nan"),
        "direction_acc": float(n_dir / n) if n else float("nan"),
        "mean_abs_delay_sec": mean_abs_delay,
        "n_switch_recordings": float(n),
    }


def _evaluate_no_switch_fp(df: pd.DataFrame, cfg: DetectorConfig) -> Dict[str, float]:
    prob_cols = [c for c in df.columns if c.startswith("p_")]
    if not prob_cols:
        raise ValueError("No p_* columns found in no-switch step predictions CSV.")

    n_rec = 0
    n_fp = 0
    for ds, g in df.groupby("dataset"):
        g = g.sort_values("event_time_sec").reset_index(drop=True)
        P = g[prob_cols].to_numpy(dtype=float)
        sw_idx, _ = _detect_switch(P, cfg)
        n_rec += 1
        if sw_idx >= 0:
            n_fp += 1

    return {
        "no_switch_fp_count": float(n_fp),
        "no_switch_fp_rate": float(n_fp / n_rec) if n_rec else float("nan"),
        "n_no_switch_recordings": float(n_rec),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate switch delay vs no-switch false-positive tradeoff over a detector parameter grid.")
    p.add_argument(
        "--real-switch-step-predictions",
        default=str(REPO_ROOT / "results" / "phase3" / "phase3_placement_switch_real_v2" / "switch_step_predictions.csv"),
        help="CSV with per-step placement probabilities for the 4 real-switch recordings.",
    )
    p.add_argument(
        "--no-switch-step-predictions",
        default=str(REPO_ROOT / "results" / "phase3" / "phase3_placement_switch_real" / "test_step_predictions.csv"),
        help="CSV with per-step placement probabilities for no-switch recordings (baseline FP set).",
    )
    p.add_argument("--max-no-switch-fp-count", type=int, default=0, help="Max allowed number of false-positive switches on the no-switch set.")
    p.add_argument("--output-dir", default=str(REPO_ROOT / "results" / "phase3" / "phase3_switch_eval_tradeoff"))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    real_step_csv = Path(args.real_switch_step_predictions).expanduser().resolve()
    no_step_csv = Path(args.no_switch_step_predictions).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df_real = pd.read_csv(real_step_csv)
    df_no = pd.read_csv(no_step_csv)

    window_steps_list = [6, 8, 10, 12]
    confirm_steps_list = [2, 3, 4, 5]
    margin_list = [0.10, 0.15, 0.20, 0.25]
    init_steps = 20
    max_no_switch_fp_count = int(args.max_no_switch_fp_count)

    rows: List[Dict[str, float]] = []
    for ws in window_steps_list:
        for cs in confirm_steps_list:
            for mg in margin_list:
                cfg = DetectorConfig(window_steps=ws, confirm_steps=cs, margin=mg, init_steps=init_steps)
                a = _evaluate_real_switch(df_real, cfg)
                b = _evaluate_no_switch_fp(df_no, cfg)
                rows.append(
                    {
                        "window_steps": float(ws),
                        "confirm_steps": float(cs),
                        "margin": float(mg),
                        "init_steps": float(init_steps),
                        "switch_detected_rate": a["switch_detected_rate"],
                        "direction_acc": a["direction_acc"],
                        "mean_abs_delay_sec": a["mean_abs_delay_sec"],
                        "no_switch_fp_rate": b["no_switch_fp_rate"],
                        "no_switch_fp_count": b["no_switch_fp_count"],
                    }
                )

    summary = pd.DataFrame(rows).sort_values(
        ["switch_detected_rate", "direction_acc", "no_switch_fp_rate", "mean_abs_delay_sec"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    required_cols = [
        "window_steps",
        "confirm_steps",
        "margin",
        "init_steps",
        "switch_detected_rate",
        "direction_acc",
        "mean_abs_delay_sec",
        "no_switch_fp_rate",
        "no_switch_fp_count",
    ]
    summary = summary[required_cols]
    summary.to_csv(out_dir / "summary.csv", index=False)

    valid = summary[
        (summary["switch_detected_rate"] == 1.0)
        & (summary["direction_acc"] == 1.0)
        & (summary["no_switch_fp_count"] <= float(max_no_switch_fp_count))
    ]
    best = valid.sort_values(["mean_abs_delay_sec", "no_switch_fp_rate"], ascending=[True, True]).head(1)

    lines: List[str] = []
    lines.append("# Phase3 switch evaluation — delay vs false-positive tradeoff")
    lines.append("")
    lines.append("This sweep evaluates the same detector configs on:")
    lines.append("- real-switch recordings (4 segments; direction + delay)")
    lines.append("- no-switch recordings (12 segments; false positives)")
    lines.append("")
    lines.append("## Inputs")
    lines.append(f"- real-switch step_predictions: `{real_step_csv}`")
    lines.append(f"- no-switch step_predictions: `{no_step_csv}`")
    lines.append("")
    lines.append("## Grid")
    lines.append("- window_steps: 6, 8, 10, 12")
    lines.append("- confirm_steps: 2, 3, 4, 5")
    lines.append("- margin: 0.10, 0.15, 0.20, 0.25")
    lines.append("- init_steps: 20")
    lines.append("")
    lines.append(f"- evaluated combos: `{len(summary)}`")
    lines.append(f"- selection rule: detected_rate=1 AND direction_acc=1 AND no_switch_fp_count<={max_no_switch_fp_count}, then minimize mean_abs_delay_sec")

    if not best.empty:
        b = best.iloc[0]
        lines.append("")
        lines.append("## Best combo under constraints")
        lines.append(
            "- window_steps=`%d`, confirm_steps=`%d`, margin=`%.2f`, init_steps=`%d`"
            % (int(b["window_steps"]), int(b["confirm_steps"]), float(b["margin"]), int(b["init_steps"]))
        )
        lines.append("- mean_abs_delay_sec: `%.4f`" % float(b["mean_abs_delay_sec"]))
        lines.append("- no_switch_fp_rate: `%.4f`" % float(b["no_switch_fp_rate"]))
        lines.append("- no_switch_fp_count: `%d`" % int(b["no_switch_fp_count"]))
        upgraded = bool(float(b["mean_abs_delay_sec"]) <= 8.0)
        lines.append("- improved_to_<=8s: `%s`" % ("yes" if upgraded else "no"))
    else:
        lines.append("")
        lines.append("## Best combo under constraints")
        lines.append("- none found under current constraint (no_switch_fp_count <= 0)")

    lines.append("")
    lines.append("## Artifacts")
    lines.append("- summary: `results/phase3/phase3_switch_eval_tradeoff/summary.csv`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "real_switch_step_predictions": str(real_step_csv),
        "no_switch_step_predictions": str(no_step_csv),
        "grid": {
            "window_steps": window_steps_list,
            "confirm_steps": confirm_steps_list,
            "margin": margin_list,
            "init_steps": init_steps,
        },
        "constraint": {"max_no_switch_fp_count": max_no_switch_fp_count},
        "best_under_constraints": best.to_dict(orient="records"),
        "required_columns": required_cols,
    }
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(out_dir / "summary.csv")
    print(out_dir / "summary.md")


if __name__ == "__main__":
    main()
