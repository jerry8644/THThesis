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

    return -1, int(np.argmax(np.mean(Pm[:init], axis=0)))


def _detect_switch(pred_probs: np.ndarray, cfg: DetectorConfig) -> Tuple[int, int]:
    """
    Returns (switch_index, new_label_id). switch_index is the first index where we declare a switch,
    or (-1, -1) if none.
    """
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


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run the placement switch detector on real recordings (which should have no switches) "
            "to estimate false positives."
        )
    )
    p.add_argument(
        "--step-predictions",
        required=True,
        help="CSV from phase3_placement_classifier_logreg.py (test_step_predictions.csv or similar).",
    )
    p.add_argument("--window-steps", type=int, default=12)
    p.add_argument("--confirm-steps", type=int, default=5)
    p.add_argument("--margin", type=float, default=0.25)
    p.add_argument("--init-steps", type=int, default=20)
    p.add_argument("--output-dir", default="", help="Default: results/phase3/phase3_switch_fp_<tag>")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    step_csv = Path(args.step_predictions).expanduser().resolve()
    df = pd.read_csv(step_csv)

    prob_cols = [c for c in df.columns if c.startswith("p_")]
    if not prob_cols:
        raise ValueError("No p_* columns found in step-predictions CSV.")
    labels = [c.replace("p_", "") for c in prob_cols]

    cfg = DetectorConfig(
        window_steps=int(args.window_steps),
        confirm_steps=int(args.confirm_steps),
        margin=float(args.margin),
        init_steps=int(args.init_steps),
    )

    out_root = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / f"phase3_switch_fp_{_now_tag()}")
    out_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for (pl, sp, ds), g in df.groupby(["placement_true", "speed", "dataset"]):
        g = g.sort_values("event_time_sec")
        P = g[prob_cols].to_numpy().astype(float)
        y = np.argmax(P, axis=1).astype(int)
        init = int(max(1, min(cfg.init_steps, len(P))))
        init_label = int(np.argmax(np.mean(_rolling_mean_probs(P, cfg.window_steps)[:init], axis=0)))

        sw_idx, sw_lab = _detect_switch(P, cfg)

        rows.append(
            {
                "dataset": str(ds),
                "placement_true": str(pl),
                "speed": str(sp),
                "n_steps": int(len(g)),
                "init_label": labels[init_label],
                "pred_majority_label": labels[int(np.bincount(y).argmax())],
                "pred_true_rate": float(np.mean((y == labels.index(str(pl))).astype(float))) if str(pl) in labels else float("nan"),
                "switch_detected": bool(sw_idx >= 0),
                "switch_step_index": int(sw_idx) if sw_idx >= 0 else -1,
                "switch_to": labels[int(sw_lab)] if sw_lab >= 0 else "",
                "config_window_steps": cfg.window_steps,
                "config_confirm_steps": cfg.confirm_steps,
                "config_margin": cfg.margin,
                "config_init_steps": cfg.init_steps,
            }
        )

    out_df = pd.DataFrame(rows).sort_values(["placement_true", "speed", "dataset"])
    out_df.to_csv(out_root / "switch_false_positive_by_recording.csv", index=False)

    n = int(len(out_df))
    n_fp = int(np.sum(out_df["switch_detected"].astype(bool)))
    fp_by = (
        out_df.groupby(["placement_true", "speed"])["switch_detected"]
        .agg(["count", "sum"])
        .reset_index()
        .rename(columns={"count": "n_recordings", "sum": "n_fp"})
    )
    fp_by.to_csv(out_root / "switch_false_positive_by_group.csv", index=False)

    result = {
        "n_recordings": n,
        "n_false_positive_switches": n_fp,
        "false_positive_rate": float(n_fp / n) if n else float("nan"),
        "config": {
            "window_steps": cfg.window_steps,
            "confirm_steps": cfg.confirm_steps,
            "margin": cfg.margin,
            "init_steps": cfg.init_steps,
        },
        "labels": labels,
        "step_predictions": str(step_csv),
    }
    (out_root / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines: List[str] = []
    lines.append("# Phase3 placement switch detector — false positive check on real recordings")
    lines.append("")
    lines.append("These recordings should each contain a single placement. Any detected switch is a false positive.")
    lines.append("")
    lines.append(f"- step_predictions: `{step_csv}`")
    lines.append("")
    lines.append("## Detector config")
    lines.append(f"- window_steps: `{cfg.window_steps}`")
    lines.append(f"- confirm_steps: `{cfg.confirm_steps}`")
    lines.append(f"- margin: `{cfg.margin}`")
    lines.append(f"- init_steps: `{cfg.init_steps}`")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- n_recordings: `{n}`")
    lines.append(f"- n_false_positive_switches: `{n_fp}`")
    lines.append(f"- false_positive_rate: `{result['false_positive_rate']}`")
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- per-recording: `{out_root / 'switch_false_positive_by_recording.csv'}`")
    lines.append(f"- grouped: `{out_root / 'switch_false_positive_by_group.csv'}`")
    lines.append(f"- result: `{out_root / 'result.json'}`")
    lines.append("")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(str(out_root / "summary.md"))


if __name__ == "__main__":
    main()
