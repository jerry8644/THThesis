#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in [here.parents[2], here.parents[1]]:
        if (cand / "data").exists():
            return cand
    return here.parents[1]


REPO_ROOT = _resolve_repo_root()
CODE_ROOT = REPO_ROOT / "code"
for p in [REPO_ROOT, CODE_ROOT]:
    sp = str(p)
    if p.exists() and sp not in sys.path:
        sys.path.insert(0, sp)

VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if not VENV_PY.exists():
    VENV_PY = REPO_ROOT / "venv" / "bin" / "python"
if VENV_PY.exists() and os.environ.get("THESIS_VENV_REEXEC") != "1":
    os.environ["THESIS_VENV_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])


G_TO_MPS2 = 9.80665


@dataclass(frozen=True)
class TrialDescriptor:
    subject: str
    pair_config: str
    orientation_deg: int
    phone_model: str
    placement: str
    source_trial_id: str
    task: str
    accel_relpath: str
    contact_relpath: str


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sanitize_trial_name(parts: Sequence[str]) -> str:
    safe_parts = [re.sub(r"[^A-Za-z0-9._-]+", "_", str(x).strip()) for x in parts if str(x).strip()]
    return "__".join(safe_parts)


def _decode_bytes(raw: bytes) -> str:
    return raw.decode("utf-8-sig", errors="replace")


def _read_text_from_zip(zf: zipfile.ZipFile, relpath: str) -> str:
    return _decode_bytes(zf.read(relpath))


def _read_text_from_path(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _iter_zip_files(zf: zipfile.ZipFile) -> List[str]:
    return [name for name in zf.namelist() if not name.endswith("/")]


def _iter_dir_files(root: Path) -> List[str]:
    return [str(p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()]


def _is_accelerometer_relpath(relpath: str) -> bool:
    parts = PurePosixPath(relpath).parts
    if not parts or parts[-1] != "Accelerometer.csv":
        return False
    if "Walkway" in parts:
        return False
    if any(part.startswith("IMU_") for part in parts):
        return False
    return True


def _extract_subject_config_deg_phone(relpath: str) -> Tuple[str, str, int, str]:
    parts = PurePosixPath(relpath).parts
    subj_idx = None
    for idx, part in enumerate(parts):
        if re.fullmatch(r"Subject\d+", part):
            subj_idx = idx
            break
    if subj_idx is None or len(parts) < subj_idx + 5:
        raise ValueError(f"Cannot parse trial structure from {relpath}")
    subject = parts[subj_idx]
    pair_config = parts[subj_idx + 1]
    deg_part = parts[subj_idx + 2]
    phone_model = parts[subj_idx + 3]
    m = re.fullmatch(r"Deg_(\d+)", deg_part)
    if not m:
        raise ValueError(f"Cannot parse orientation from {relpath}")
    orientation_deg = int(m.group(1))
    return subject, pair_config, orientation_deg, phone_model


def _platform_from_phone_model(phone_model: str) -> str:
    lower = phone_model.lower()
    if "iphone" in lower or lower.startswith("ios"):
        return "ios"
    if "android" in lower or "samsung" in lower or "pixel" in lower:
        return "android"
    return "unknown"


def _parse_pair_config(pair_config: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for platform, loc in re.findall(r"(ios|android)(back|thigh)", pair_config.lower()):
        if loc == "back":
            mapping[platform] = "lower_back"
        elif loc == "thigh":
            mapping[platform] = "right_lateral_thigh"
    return mapping


def _infer_task(contact_name: str, contact_text: str) -> str:
    probe = f"{contact_name}\n{contact_text[:400]}".lower()
    if "freewalk+obs" in probe or "fwob" in probe:
        return "combined_freewalk_obs"
    if "obstacle" in probe and "freewalk" in probe:
        return "combined_freewalk_obs"
    if "obstacle" in probe or "obs" in probe:
        return "obstacle_avoidance"
    if "freewalk" in probe or "normal gait" in probe:
        return "free_walk"
    return "combined_freewalk_obs"


def _find_contact_relpath(relpaths: Sequence[str], accel_relpath: str) -> Optional[str]:
    accel_parent = PurePosixPath(accel_relpath).parent
    trial_root = accel_parent.parent
    contact_prefix = f"{trial_root.as_posix()}/Walkway/"
    candidates = [
        rel
        for rel in relpaths
        if rel.startswith(contact_prefix) and rel.lower().endswith("contact.txt")
    ]
    if not candidates:
        return None
    return sorted(candidates)[0]


def _build_descriptors(
    relpaths: Sequence[str],
    read_text_fn: Any,
) -> List[TrialDescriptor]:
    out: List[TrialDescriptor] = []
    for relpath in sorted(relpaths):
        if not _is_accelerometer_relpath(relpath):
            continue
        subject, pair_config, orientation_deg, phone_model = _extract_subject_config_deg_phone(relpath)
        placement_map = _parse_pair_config(pair_config)
        platform = _platform_from_phone_model(phone_model)
        placement = placement_map.get(platform, "unknown")
        contact_relpath = _find_contact_relpath(relpaths, relpath)
        if contact_relpath is None:
            continue
        contact_text = read_text_fn(contact_relpath)
        task = _infer_task(PurePosixPath(contact_relpath).name, contact_text)
        out.append(
            TrialDescriptor(
                subject=subject,
                pair_config=pair_config,
                orientation_deg=orientation_deg,
                phone_model=phone_model,
                placement=placement,
                source_trial_id=_sanitize_trial_name([subject, pair_config, f"deg_{orientation_deg}"]),
                task=task,
                accel_relpath=relpath,
                contact_relpath=contact_relpath,
            )
        )
    return out


def _read_csv_flexible(text: str, *, sep: str = ",") -> pd.DataFrame:
    return pd.read_csv(StringIO(text), sep=sep)


def _load_accelerometer_df(text: str) -> Tuple[pd.DataFrame, str]:
    df = _read_csv_flexible(text, sep=",")
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    time_col = lower_map.get("seconds_elapsed")
    x_col = lower_map.get("x")
    y_col = lower_map.get("y")
    z_col = lower_map.get("z")
    if time_col is None or x_col is None or y_col is None or z_col is None:
        raise ValueError(f"Accelerometer columns not found: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "Time (s)": pd.to_numeric(df[time_col], errors="coerce"),
            "Linear Acceleration x (m/s^2)": pd.to_numeric(df[x_col], errors="coerce"),
            "Linear Acceleration y (m/s^2)": pd.to_numeric(df[y_col], errors="coerce"),
            "Linear Acceleration z (m/s^2)": pd.to_numeric(df[z_col], errors="coerce"),
        }
    ).dropna()
    if out.empty:
        raise ValueError("Accelerometer file is empty after numeric coercion")

    out["Time (s)"] = out["Time (s)"] - float(out["Time (s)"].iloc[0])
    max_abs = float(
        np.nanmax(
            np.abs(
                out[
                    [
                        "Linear Acceleration x (m/s^2)",
                        "Linear Acceleration y (m/s^2)",
                        "Linear Acceleration z (m/s^2)",
                    ]
                ].to_numpy(dtype=float)
            )
        )
    )
    unit_assumption = "native_mps2"
    if np.isfinite(max_abs) and max_abs < 5.0:
        unit_assumption = "g_to_mps2"
        for col in [
            "Linear Acceleration x (m/s^2)",
            "Linear Acceleration y (m/s^2)",
            "Linear Acceleration z (m/s^2)",
        ]:
            out[col] = out[col] * G_TO_MPS2

    arr = out[
        [
            "Linear Acceleration x (m/s^2)",
            "Linear Acceleration y (m/s^2)",
            "Linear Acceleration z (m/s^2)",
        ]
    ].to_numpy(dtype=float)
    out["Absolute acceleration (m/s^2)"] = np.sqrt(np.sum(arr**2, axis=1))
    return out, unit_assumption


def _extract_contact_table(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("Time (sec.)"):
            start_idx = idx
            break
    if start_idx is None:
        raise ValueError("Walkway contact header not found")
    table_text = "\n".join(lines[start_idx:])
    df = pd.read_csv(StringIO(table_text), sep=";", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[df.columns[0]])
    if df.empty:
        raise ValueError("Walkway contact table is empty")
    return df


def _transition_indices(binary: np.ndarray, rising: bool) -> List[int]:
    x = (np.asarray(binary, dtype=float) > 0.5).astype(int)
    prev = np.concatenate([[0], x[:-1]]) if rising else np.concatenate([[x[0]], x[:-1]])
    curr = x
    if rising:
        idxs = np.where((prev == 0) & (curr == 1))[0]
    else:
        idxs = np.where((prev == 1) & (curr == 0))[0]
    return [int(i) for i in idxs.tolist()]


def _load_walkway_events(text: str) -> Dict[str, Any]:
    df = _extract_contact_table(text)
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    time_col = next((c for k, c in lower_map.items() if k.startswith("time (sec")), None)
    left_col = lower_map.get("left foot contact")
    right_col = lower_map.get("right foot contact")
    if time_col is None or left_col is None or right_col is None:
        raise ValueError(f"Walkway contact columns not found: {list(df.columns)}")

    t = df[time_col].to_numpy(dtype=float)
    t = t - float(t[0])
    left = df[left_col].to_numpy(dtype=float)
    right = df[right_col].to_numpy(dtype=float)

    left_hs_idx = _transition_indices(left, rising=True)
    right_hs_idx = _transition_indices(right, rising=True)
    left_to_idx = _transition_indices(left, rising=False)
    right_to_idx = _transition_indices(right, rising=False)

    return {
        "left_hs_indices": left_hs_idx,
        "right_hs_indices": right_hs_idx,
        "left_to_indices": left_to_idx,
        "right_to_indices": right_to_idx,
        "all_hs_times_sec": sorted(float(t[i]) for i in set(left_hs_idx + right_hs_idx) if 0 <= i < len(t)),
        "all_to_times_sec": sorted(float(t[i]) for i in set(left_to_idx + right_to_idx) if 0 <= i < len(t)),
        "sampling_rate_hz": float(1.0 / np.median(np.diff(t))) if len(t) >= 2 and np.median(np.diff(t)) > 0 else float("nan"),
    }


def _write_trial(
    out_root: Path,
    desc: TrialDescriptor,
    accel_df: pd.DataFrame,
    accel_unit_assumption: str,
    walkway_events: Dict[str, Any],
) -> Dict[str, Any]:
    trial_name = _sanitize_trial_name(
        [
            desc.subject,
            desc.phone_model,
            desc.placement,
            f"deg_{desc.orientation_deg}",
            desc.pair_config,
        ]
    )
    trial_dir = out_root / trial_name / "Data 1"
    trial_dir.mkdir(parents=True, exist_ok=True)
    accel_df.to_csv(trial_dir / "Raw Data.csv", index=False)

    gt = {
        **walkway_events,
        "source": "wearables_for_gait_smartphone_walkway",
        "reference_type": "walkway_contact_transition",
        "primary_reference": "contact_onset",
        "sensitivity_reference": "contact_offset",
        "subject": desc.subject,
        "phone_model": desc.phone_model,
        "placement": desc.placement,
        "orientation_deg": int(desc.orientation_deg),
        "task": desc.task,
        "source_trial_id": desc.source_trial_id,
        "pair_config": desc.pair_config,
        "accel_unit_assumption": accel_unit_assumption,
    }
    (trial_dir.parent / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")

    t = accel_df["Time (s)"].to_numpy(dtype=float)
    fs = float(1.0 / np.median(np.diff(t))) if len(t) >= 2 and np.median(np.diff(t)) > 0 else float("nan")
    return {
        "subject": desc.subject,
        "trial": trial_name,
        "source_trial_id": desc.source_trial_id,
        "pair_config": desc.pair_config,
        "phone_model": desc.phone_model,
        "placement": desc.placement,
        "orientation_deg": int(desc.orientation_deg),
        "task": desc.task,
        "n_samples": int(len(accel_df)),
        "duration_sec": float(t[-1] - t[0]) if len(t) >= 2 else 0.0,
        "sampling_rate_hz": fs,
        "n_hs_left": int(len(walkway_events["left_hs_indices"])),
        "n_hs_right": int(len(walkway_events["right_hs_indices"])),
        "n_to_left": int(len(walkway_events["left_to_indices"])),
        "n_to_right": int(len(walkway_events["right_to_indices"])),
        "reference_source": "walkway_contact_transition",
        "accel_unit_assumption": accel_unit_assumption,
    }


def _write_summary(out_root: Path, rows: List[Dict[str, Any]], input_path: Path) -> None:
    df = pd.DataFrame(rows).sort_values(["subject", "placement", "phone_model"]).reset_index(drop=True)
    df.to_csv(out_root / "summary.csv", index=False)

    is_sample = "sample" in input_path.name.lower()
    lines = [
        "# Wearables Smartphone-Walkway Loader",
        "",
        f"- input_path: `{input_path}`",
        f"- trials_written: `{int(len(df))}`",
        f"- subjects: `{int(df['subject'].nunique()) if not df.empty else 0}`",
        f"- placements: `{', '.join(sorted(df['placement'].dropna().astype(str).unique())) if not df.empty else ''}`",
        f"- tasks: `{', '.join(sorted(df['task'].dropna().astype(str).unique())) if not df.empty else ''}`",
        "",
    ]
    if is_sample:
        lines.extend(
            [
                "## Note",
                "",
                "- exploratory plumbing check only",
                "- sample zip does not justify formal cross-placement / orientation / gait-task conclusions",
                "- `combined_freewalk_obs` means the loader kept the unsplit sample recording as one trial",
                "",
            ]
        )
    lines.extend(
        [
            "## Files",
            "",
            f"- `{out_root / 'summary.csv'}`",
            f"- converted trial roots under `{out_root}`",
        ]
    )
    (out_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert wearables-for-gait smartphone IMU + walkway sample/root into thesis pipeline format.")
    p.add_argument(
        "--input-path",
        default=str(REPO_ROOT / "data" / "public_datasets" / "wearables_for_gait_smartphone_walkway" / "SAMPLERAWDATA.zip"),
        help="Path to dataset root directory or sample zip.",
    )
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: data/public_datasets/wearables_for_gait_smartphone_walkway/converted_<tag>",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input_path).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    out_root = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT
        / "data"
        / "public_datasets"
        / "wearables_for_gait_smartphone_walkway"
        / f"converted_{_now_tag()}"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            relpaths = _iter_zip_files(zf)
            descriptors = _build_descriptors(relpaths, lambda rel: _read_text_from_zip(zf, rel))
            for desc in descriptors:
                accel_df, accel_unit_assumption = _load_accelerometer_df(_read_text_from_zip(zf, desc.accel_relpath))
                walkway_events = _load_walkway_events(_read_text_from_zip(zf, desc.contact_relpath))
                rows.append(_write_trial(out_root, desc, accel_df, accel_unit_assumption, walkway_events))
    elif input_path.is_dir():
        relpaths = _iter_dir_files(input_path)
        descriptors = _build_descriptors(relpaths, lambda rel: _read_text_from_path(input_path / rel))
        for desc in descriptors:
            accel_df, accel_unit_assumption = _load_accelerometer_df(_read_text_from_path(input_path / desc.accel_relpath))
            walkway_events = _load_walkway_events(_read_text_from_path(input_path / desc.contact_relpath))
            rows.append(_write_trial(out_root, desc, accel_df, accel_unit_assumption, walkway_events))
    else:
        raise ValueError(f"Unsupported input path: {input_path}")

    if not rows:
        raise RuntimeError(f"No usable smartphone accelerometer + walkway contact pairs found in {input_path}")
    _write_summary(out_root, rows, input_path)
    print(out_root)


if __name__ == "__main__":
    main()
