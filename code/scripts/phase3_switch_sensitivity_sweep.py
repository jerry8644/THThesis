#!/usr/bin/env python3
from __future__ import annotations

import json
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


def _evaluate_combo(df: pd.DataFrame, cfg: DetectorConfig) -> Dict[str, float]:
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
    n_false = int(
        ((eval_df["detected"] == False) | (eval_df["direction_correct"] == False)).sum()  # noqa: E712
    ) if n else 0

    mean_abs_delay = float(eval_df.loc[eval_df["detected"], "delay_sec"].abs().mean()) if n_detect else float("nan")

    return {
        "detected_rate": float(n_detect / n) if n else float("nan"),
        "direction_acc": float(n_dir / n) if n else float("nan"),
        "mean_abs_delay_sec": mean_abs_delay,
        "false_switch_count": float(n_false),
        "n_recordings": float(n),
        "n_detected": float(n_detect),
        "n_direction_correct": float(n_dir),
    }


def main() -> None:
    step_csv = REPO_ROOT / "results" / "phase3" / "phase3_placement_switch_real_v2" / "switch_step_predictions.csv"
    out_dir = REPO_ROOT / "results" / "phase3" / "phase3_switch_real_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(step_csv)

    window_steps_list = [6, 8, 10, 12]
    confirm_steps_list = [2, 3, 4, 5]
    margin_list = [0.10, 0.15, 0.20, 0.25]
    init_steps = 20

    rows: List[Dict[str, float]] = []
    for ws in window_steps_list:
        for cs in confirm_steps_list:
            for mg in margin_list:
                cfg = DetectorConfig(window_steps=ws, confirm_steps=cs, margin=mg, init_steps=init_steps)
                met = _evaluate_combo(df, cfg)
                rows.append(
                    {
                        "window_steps": float(ws),
                        "confirm_steps": float(cs),
                        "margin": float(mg),
                        "init_steps": float(init_steps),
                        "detected_rate": met["detected_rate"],
                        "direction_acc": met["direction_acc"],
                        "mean_abs_delay_sec": met["mean_abs_delay_sec"],
                        "false_switch_count": met["false_switch_count"],
                    }
                )

    summary = pd.DataFrame(rows).sort_values(
        ["detected_rate", "direction_acc", "mean_abs_delay_sec", "false_switch_count"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    required_cols = [
        "window_steps",
        "confirm_steps",
        "margin",
        "init_steps",
        "detected_rate",
        "direction_acc",
        "mean_abs_delay_sec",
        "false_switch_count",
    ]
    summary = summary[required_cols]
    summary.to_csv(out_dir / "summary.csv", index=False)

    valid = summary[(summary["detected_rate"] == 1.0) & (summary["direction_acc"] == 1.0)]
    best = valid.sort_values(["mean_abs_delay_sec", "false_switch_count"], ascending=[True, True]).head(1)

    lines: List[str] = []
    lines.append("# Phase3 switch detector sensitivity sweep")
    lines.append("")
    lines.append("- step_predictions: `results/phase3/phase3_placement_switch_real_v2/switch_step_predictions.csv`")
    lines.append("- fixed recordings: 4 Task7 real-switch recordings")
    lines.append("")
    lines.append("## Grid")
    lines.append("- window_steps: 6, 8, 10, 12")
    lines.append("- confirm_steps: 2, 3, 4, 5")
    lines.append("- margin: 0.10, 0.15, 0.20, 0.25")
    lines.append("- init_steps: 20")
    lines.append("")
    lines.append(f"- evaluated combos: `{len(summary)}`")

    if not best.empty:
        b = best.iloc[0]
        lines.append("")
        lines.append("## Best combo under constraints (detected_rate=1.0 and direction_acc=1.0)")
        lines.append(
            "- window_steps=`%d`, confirm_steps=`%d`, margin=`%.2f`, init_steps=`%d`"
            % (int(b["window_steps"]), int(b["confirm_steps"]), float(b["margin"]), int(b["init_steps"]))
        )
        lines.append("- mean_abs_delay_sec: `%.4f`" % float(b["mean_abs_delay_sec"]))
        lines.append("- false_switch_count: `%d`" % int(b["false_switch_count"]))
        upgraded = bool(float(b["mean_abs_delay_sec"]) <= 8.0)
        lines.append("- improved_to_<=8s: `%s`" % ("yes" if upgraded else "no"))

    lines.append("")
    lines.append("## Artifacts")
    lines.append("- summary: `results/phase3/phase3_switch_real_sweep/summary.csv`")
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "step_predictions": str(step_csv),
        "n_combos": int(len(summary)),
        "required_columns": required_cols,
        "best_under_constraints": best.to_dict(orient="records"),
    }
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(out_dir / "summary.csv")
    print(out_dir / "summary.md")


if __name__ == "__main__":
    main()
