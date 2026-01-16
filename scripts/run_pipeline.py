#!/usr/bin/env python3
"""Entry point to run the heuristic pipeline end-to-end.

This script is intentionally thin: keep the real implementation in `src/`.
"""
from pathlib import Path
import json
import time
import sys
import os
from typing import Dict, List, Set

# Ensure repo root is on sys.path when run via MCP task runner.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Always prefer venv Python when available.
VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

from src.heuristic_pipeline import main as pipeline_main  # type: ignore
from src.phase1_recurrence import run_phase1_recurrence
from src.phase1_event_proxy import run_phase1_event_proxy
from src.phase1_frequency import run_phase1_frequency


def _parse_args(argv: List[str]) -> Dict[str, object]:
    parsed: Dict[str, object] = {}
    for item in argv:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        if "," in value:
            value_out: object = [v for v in value.split(",") if v]
        else:
            value_out = value
        parsed[key.strip()] = value_out
    return parsed


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _float_tag(value: float) -> str:
    # Stable directory-friendly tag like "w0p25" (0.25).
    return f"{value:.2f}".replace(".", "p").rstrip("0").rstrip("p")


def _get(parsed: Dict[str, object], key: str, default: object) -> object:
    return parsed.get(key, default)


def main():
    parsed = _parse_args(sys.argv[1:])
    mode = str(parsed.get("mode", "default"))
    if mode == "default" and "event_proxy.type" in parsed:
        mode = "phase1_event_proxy"
    if mode == "default" and "analysis.type" in parsed:
        mode = "phase1_frequency"
    t0 = time.time()

    if mode == "phase1_exploration":
        allowed_keys: Set[str] = {
            "data_path",
            "mode",
            "signal.type",
            "signal.use_magnitude",
            "windowing.window_length_sec",
            "windowing.step_sec",
            "windowing.window_step_sec",
            "preprocessing.detrend",
            "preprocessing.per_window_demean",
            "preprocessing.per_window_normalize",
            "feature_extraction.type",
            "feature_extraction.use_peaks",
            "feature_extraction.use_rules",
            "similarity.metric",
            "masking.ignore_nearby_windows_sec",
            "outputs",
        }
        unknown = sorted(set(parsed.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"Unknown args for phase1_exploration: {unknown}")

        data_path = str(_get(parsed, "data_path", "data/raw/iphone_walk_normal_60_sec"))
        signal_type = str(_get(parsed, "signal.type", "acceleration"))
        if signal_type != "acceleration":
            raise ValueError(f"Unsupported signal.type: {signal_type}")

        use_magnitude = _parse_bool(_get(parsed, "signal.use_magnitude", True))
        window_length_sec = float(_get(parsed, "windowing.window_length_sec", 1.0))
        step_sec = float(_get(parsed, "windowing.step_sec", 0.25))
        step_sec_alias = _get(parsed, "windowing.window_step_sec", None)
        if step_sec_alias is not None and float(step_sec_alias) != step_sec:
            raise ValueError(
                "windowing.step_sec and windowing.window_step_sec must match"
            )
        detrend = _parse_bool(_get(parsed, "preprocessing.detrend", False))
        if detrend:
            raise ValueError("preprocessing.detrend is not supported in phase1_exploration")

        per_window_demean = _parse_bool(_get(parsed, "preprocessing.per_window_demean", True))
        per_window_normalize = _parse_bool(
            _get(parsed, "preprocessing.per_window_normalize", True)
        )

        feature_type = str(_get(parsed, "feature_extraction.type", "raw_shape"))
        if feature_type != "raw_shape":
            raise ValueError(f"Unsupported feature_extraction.type: {feature_type}")

        use_peaks = _parse_bool(_get(parsed, "feature_extraction.use_peaks", False))
        use_rules = _parse_bool(_get(parsed, "feature_extraction.use_rules", False))
        if use_peaks or use_rules:
            raise ValueError("feature_extraction.use_peaks/use_rules must be false")

        similarity_metric = str(_get(parsed, "similarity.metric", "shape_distance"))
        if similarity_metric != "shape_distance":
            raise ValueError(f"Unsupported similarity.metric: {similarity_metric}")

        ignore_nearby_windows_sec = float(_get(parsed, "masking.ignore_nearby_windows_sec", 1.0))
        outputs = _get(parsed, "outputs", ["distance_matrix", "distance_distribution", "recurrence_plot"])
        if isinstance(outputs, str):
            outputs = [outputs]

        dataset_name = Path(data_path).name
        w_tag = _float_tag(window_length_sec)
        s_tag = _float_tag(step_sec)
        out_dir = Path("results") / dataset_name / "phase1_exploration" / f"w{w_tag}_s{s_tag}"

        run_phase1_recurrence(
            {
                "data_path": data_path,
                "use_magnitude": use_magnitude,
                "window_length_sec": window_length_sec,
                "step_sec": step_sec,
                "per_window_demean": per_window_demean,
                "per_window_normalize": per_window_normalize,
                "ignore_nearby_windows_sec": ignore_nearby_windows_sec,
                "outputs": outputs,
                "output_dir": str(out_dir),
            }
        )
    elif mode == "phase1_event_proxy":
        allowed_keys = {
            "data_path",
            "shuffle_time",
            "mode",
            "signal.type",
            "signal.use_magnitude",
            "event_proxy.type",
            "event_proxy.polarity",
            "event_proxy.min_separation_sec",
            "event_proxy.reuse_events",
            "shuffle.target",
            "shuffle.mode",
            "null_model.type",
            "null_model.rebuild_times",
            "null_model.seed",
            "analysis.compute_intervals",
            "outputs",
        }
        unknown = sorted(set(parsed.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"Unknown args for phase1_event_proxy: {unknown}")

        data_path = str(_get(parsed, "data_path", "data/raw/iphone_walk_normal_60_sec"))
        shuffle_time = _parse_bool(_get(parsed, "shuffle_time", False))
        signal_type = str(_get(parsed, "signal.type", "acceleration"))
        if signal_type != "acceleration":
            raise ValueError(f"Unsupported signal.type: {signal_type}")

        use_magnitude = _parse_bool(_get(parsed, "signal.use_magnitude", True))
        event_type = str(_get(parsed, "event_proxy.type", "local_extrema"))
        polarity = str(_get(parsed, "event_proxy.polarity", "both"))
        min_separation_sec = float(_get(parsed, "event_proxy.min_separation_sec", 0.15))
        reuse_events = _parse_bool(_get(parsed, "event_proxy.reuse_events", False))
        shuffle_target = str(_get(parsed, "shuffle.target", ""))
        shuffle_mode = str(_get(parsed, "shuffle.mode", ""))
        null_model_type = str(_get(parsed, "null_model.type", ""))
        null_model_rebuild = _parse_bool(_get(parsed, "null_model.rebuild_times", False))
        null_model_seed = _get(parsed, "null_model.seed", 0)
        compute_intervals = _parse_bool(_get(parsed, "analysis.compute_intervals", True))
        outputs = _get(parsed, "outputs", ["interval_distribution", "interval_time_series"])
        if isinstance(outputs, str):
            outputs = [outputs]

        dataset_name = Path(data_path).name
        sep_tag = _float_tag(min_separation_sec)
        if shuffle_time:
            raise ValueError("shuffle_time is not supported for phase1_event_proxy")
        if shuffle_target and shuffle_target != "event_times":
            raise ValueError(f"Unsupported shuffle.target: {shuffle_target}")
        if shuffle_mode and shuffle_mode != "permutation":
            raise ValueError(f"Unsupported shuffle.mode: {shuffle_mode}")
        if null_model_type and null_model_type != "shuffle_intervals":
            raise ValueError(f"Unsupported null_model.type: {null_model_type}")
        if shuffle_target:
            shuffle_tag = "shuffle-event_times"
        elif null_model_type == "shuffle_intervals":
            shuffle_tag = "shuffle-intervals"
        else:
            shuffle_tag = "ordered"
        out_dir = (
            Path("results")
            / dataset_name
            / "phase1_event_proxy"
            / f"sep{sep_tag}_{shuffle_tag}"
        )
        reuse_events_path = (
            Path("results")
            / dataset_name
            / "phase1_event_proxy"
            / f"sep{sep_tag}_ordered"
            / "event_times.npy"
        )

        run_phase1_event_proxy(
            {
                "data_path": data_path,
                "shuffle_time": shuffle_time,
                "use_magnitude": use_magnitude,
                "event_type": event_type,
                "polarity": polarity,
                "min_separation_sec": min_separation_sec,
                "reuse_events": reuse_events,
                "reuse_events_path": str(reuse_events_path),
                "shuffle_target": shuffle_target,
                "shuffle_mode": shuffle_mode,
                "null_model_type": null_model_type,
                "null_model_rebuild": null_model_rebuild,
                "null_model_seed": null_model_seed,
                "compute_intervals": compute_intervals,
                "outputs": outputs,
                "output_dir": str(out_dir),
            }
        )
    elif mode == "phase1_frequency":
        allowed_keys = {
            "data_path",
            "mode",
            "signal.type",
            "signal.use_magnitude",
            "preprocessing.detrend",
            "preprocessing.normalize",
            "preprocessing.bandpass_hz",
            "analysis.type",
            "analysis.method",
            "analysis.window_sec",
            "analysis.overlap",
            "outputs",
        }
        unknown = sorted(set(parsed.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"Unknown args for phase1_frequency: {unknown}")

        data_path = str(_get(parsed, "data_path", "data/raw/iphone_walk_normal_60_sec"))
        signal_type = str(_get(parsed, "signal.type", "acceleration"))
        if signal_type != "acceleration":
            raise ValueError(f"Unsupported signal.type: {signal_type}")

        use_magnitude = _parse_bool(_get(parsed, "signal.use_magnitude", True))
        detrend = _parse_bool(_get(parsed, "preprocessing.detrend", False))
        normalize = _parse_bool(_get(parsed, "preprocessing.normalize", False))
        bandpass_hz = _get(parsed, "preprocessing.bandpass_hz", "")
        analysis_type = str(_get(parsed, "analysis.type", "frequency"))
        if analysis_type != "frequency":
            raise ValueError(f"Unsupported analysis.type: {analysis_type}")
        method = str(_get(parsed, "analysis.method", "power_spectrum"))
        window_sec = float(_get(parsed, "analysis.window_sec", 10.0))
        overlap = float(_get(parsed, "analysis.overlap", 0.5))
        outputs = _get(parsed, "outputs", ["power_spectrum"])
        if isinstance(outputs, str):
            outputs = [outputs]

        dataset_name = Path(data_path).name
        out_dir = Path("results") / dataset_name / "phase1_frequency"

        run_phase1_frequency(
            {
                "data_path": data_path,
                "use_magnitude": use_magnitude,
                "detrend": detrend,
                "normalize": normalize,
                "bandpass_hz": bandpass_hz,
                "method": method,
                "window_sec": window_sec,
                "overlap": overlap,
                "outputs": outputs,
                "output_dir": str(out_dir),
            }
        )
    else:
        pipeline_main()

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "last_run.json").write_text(json.dumps({
        "task": "run_pipeline",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 3),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
