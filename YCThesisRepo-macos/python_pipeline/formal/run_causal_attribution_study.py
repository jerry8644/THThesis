"""Run the corpus-conditioned token/layer causal attribution study."""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as importlib_metadata
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .causal_attribution import (
        collect_ordered_token_loss_paths,
        ordered_layer_attribution,
        select_causal_attribution_cohort,
        summarize_causal_attribution,
    )
    from .evaluation_manifests import load_manifest
    from .hermite_batch_evaluator import (
        CircuitFaithfulHermiteEvaluator,
        native_evaluator_runtime_identity,
    )
except ImportError:
    from causal_attribution import (
        collect_ordered_token_loss_paths,
        ordered_layer_attribution,
        select_causal_attribution_cohort,
        summarize_causal_attribution,
    )
    from evaluation_manifests import load_manifest
    from hermite_batch_evaluator import (
        CircuitFaithfulHermiteEvaluator,
        native_evaluator_runtime_identity,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = (
    PROJECT_ROOT
    / "experiments/corpus_conditioned_causal_attribution/protocol.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results/corpus_conditioned_causal_attribution"
)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_hash(record: dict[str, Any]) -> str:
    unsigned = dict(record)
    unsigned.pop("record_sha256", None)
    return hashlib.sha256(_canonical_bytes(unsigned)).hexdigest()


def validate_or_write_identity(
    path: Path,
    identity: dict[str, Any],
) -> str:
    """Write an immutable identity or reject a non-identical resume."""

    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != identity:
            raise ValueError(f"existing identity does not match {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_canonical_bytes(identity))
    return hashlib.sha256(_canonical_bytes(identity)).hexdigest()


def append_hashed_record(
    path: Path,
    record: dict[str, Any],
    *,
    run_identity_sha256: str,
) -> dict[str, Any]:
    """Append one provenance-bound record with an independent content hash."""

    value = {
        **record,
        "run_identity_sha256": run_identity_sha256,
    }
    value["record_sha256"] = _record_hash(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_canonical_bytes(value).decode("utf-8") + "\n")
    return value


def load_hashed_records(
    path: Path,
    *,
    run_identity_sha256: str,
    expected_sample_ids: Iterable[str],
    expected_schema_version: str | None = None,
) -> list[dict[str, Any]]:
    """Load an append-only resume prefix and validate identity and hashes."""

    expected = list(expected_sample_ids)
    if not path.is_file():
        return []
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) > len(expected):
        raise ValueError(f"resume record count exceeds cohort in {path}")
    for index, record in enumerate(records):
        if record.get("run_identity_sha256") != run_identity_sha256:
            raise ValueError(f"resume identity mismatch in {path}")
        if record.get("sample_id") != expected[index]:
            raise ValueError(f"resume sample order mismatch in {path}")
        if (
            expected_schema_version is not None
            and record.get("schema_version") != expected_schema_version
        ):
            raise ValueError(f"resume record schema mismatch in {path}")
        if record.get("record_sha256") != _record_hash(record):
            raise ValueError(f"resume record hash mismatch in {path}")
    return records


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _config_lut_path(config_path: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    value = config.get("python_lut_path") or config["lut_path"]
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    project_candidate = PROJECT_ROOT / candidate
    if project_candidate.is_file():
        return project_candidate
    return config_path.parent / candidate


def _load_protocol(path: Path) -> tuple[dict[str, Any], str]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if (
        protocol.get("schema_version")
        != "corpus-conditioned-causal-attribution-protocol-v1"
    ):
        raise ValueError("unsupported causal attribution protocol")
    if int(protocol["budget"]) != 512:
        raise ValueError("causal attribution study is frozen to budget 512")
    if int(protocol["max_length"]) != 64:
        raise ValueError("causal attribution study requires max_length 64")
    expected_cells = {
        (model, corpus)
        for model in protocol["models"]
        for corpus in protocol["corpora"]
    }
    device_cells = {
        (model, corpus)
        for model, corpora in protocol.get("source_devices", {}).items()
        for corpus, device in corpora.items()
        if device in {"cpu", "mps"}
    }
    if device_cells != expected_cells:
        raise ValueError(
            "protocol must pin a valid source device for every cell"
        )
    return protocol, hashlib.sha256(_canonical_bytes(protocol)).hexdigest()


def _load_anchors(
    root: Path,
    protocol: dict[str, Any],
    *,
    expected_sha256: str,
) -> dict[str, dict[str, Any]]:
    source_path = _resolve(root, protocol["population_summary"])
    if _sha256(source_path) != expected_sha256:
        raise ValueError("population summary identity mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    anchors = {}
    for cell in source["cells"]:
        if int(cell["budget"]) != int(protocol["budget"]):
            continue
        key = f"{cell['model']}|{cell['corpus']}"
        anchors[key] = {
            "budget": int(cell["budget"]),
            "relative_perplexity_change": float(
                cell["relative_perplexity_change"]
            ),
            "relative_perplexity_change_ci95": [
                float(value)
                for value in cell["relative_perplexity_change_ci95"]
            ],
            "sample_count": int(cell["sample_count"]),
            "last_token_top1_agreement": float(
                cell["last_token_top1_agreement"]
            ),
            "source": protocol["population_summary"],
            "source_device": protocol["source_devices"][cell["model"]][
                cell["corpus"]
            ],
        }
    expected = {
        f"{model}|{corpus}"
        for model in protocol["models"]
        for corpus in protocol["corpora"]
    }
    if set(anchors) != expected:
        raise ValueError("population summary does not contain all anchors")
    return anchors


def _build_cohort(
    root: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    source_path = _resolve(root, protocol["signed_records"])
    source = json.loads(source_path.read_text(encoding="utf-8"))
    cohort = select_causal_attribution_cohort(
        source,
        budget=int(protocol["budget"]),
        per_stratum=int(protocol["per_stratum"]),
        near_zero_delta_nll=float(protocol["near_zero_delta_nll"]),
    )
    manifests = {
        corpus: load_manifest(_resolve(root, entry["manifest"]))
        for corpus, entry in protocol["corpora"].items()
    }
    for corpus, manifest in manifests.items():
        expected_hash = protocol["corpora"][corpus]["manifest_sha256"]
        if manifest["manifest_sha256"] != expected_hash:
            raise ValueError(f"manifest hash mismatch for {corpus}")
    for key, cell in cohort["cells"].items():
        _model, corpus = key.split("|", 1)
        samples = manifests[corpus]["samples"]
        for selected in cell["selected"]:
            sample_index = int(selected["sample_index"])
            if sample_index < 0 or sample_index >= len(samples):
                raise ValueError(f"cohort sample is outside {corpus}")
            sample = samples[sample_index]
            if int(sample["manifest_index"]) != sample_index:
                raise ValueError(f"non-canonical manifest order for {corpus}")
            selected.update(
                {
                    "sample_id": sample["sample_id"],
                    "text_sha256": sample["text_sha256"],
                }
            )
    cohort["source_path"] = protocol["signed_records"]
    cohort["source_path_sha256"] = _sha256(source_path)
    cohort["manifests"] = {
        corpus: {
            "path": entry["manifest"],
            "manifest_sha256": manifests[corpus]["manifest_sha256"],
            "sample_count": manifests[corpus]["sample_count"],
        }
        for corpus, entry in protocol["corpora"].items()
    }
    return cohort


def _runtime_identity() -> dict[str, Any]:
    packages = {}
    for package in ("numpy", "torch", "transformers"):
        try:
            packages[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    return {
        "python": sys.version,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": packages,
        "native_evaluator": native_evaluator_runtime_identity(),
    }


def _study_identity(
    protocol_path: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    cohort: dict[str, Any],
    *,
    workers: int,
) -> dict[str, Any]:
    implementation = (
        PROJECT_ROOT
        / "python_pipeline/formal/causal_attribution.py",
        PROJECT_ROOT
        / "python_pipeline/formal/evaluation_manifests.py",
        PROJECT_ROOT
        / "python_pipeline/formal/hermite_batch_evaluator.py",
        PROJECT_ROOT
        / "python_pipeline/formal/run_causal_attribution_study.py",
        PROJECT_ROOT / "python_pipeline/native/hermite_eval.cpp",
    )
    population_summary_path = _resolve(
        PROJECT_ROOT, protocol["population_summary"]
    )
    configs = {}
    for model, entry in protocol["models"].items():
        config_path = _resolve(PROJECT_ROOT, entry["config"])
        lut_path = _config_lut_path(config_path)
        configs[model] = {
            "config": entry["config"],
            "config_sha256": _sha256(config_path),
            "lut_path": str(lut_path.relative_to(PROJECT_ROOT)),
            "lut_sha256": _sha256(lut_path),
        }
    return {
        "schema_version": "causal-attribution-study-identity-v2",
        "protocol_path": str(protocol_path.relative_to(PROJECT_ROOT)),
        "protocol_sha256": protocol_sha256,
        "cohort_sha256": hashlib.sha256(
            _canonical_bytes(cohort)
        ).hexdigest(),
        "source_devices": protocol["source_devices"],
        "population_summary": {
            "path": protocol["population_summary"],
            "sha256": _sha256(population_summary_path),
        },
        "workers": workers,
        "configs": configs,
        "implementation": {
            str(path.relative_to(PROJECT_ROOT)): _sha256(path)
            for path in implementation
        },
        "causal_analysis_seams_sha256": hashlib.sha256(
            "\n\n".join(
                inspect.getsource(function)
                for function in (
                    collect_ordered_token_loss_paths,
                    ordered_layer_attribution,
                    select_causal_attribution_cohort,
                    summarize_causal_attribution,
                )
            ).encode("utf-8")
        ).hexdigest(),
        "model_runner_seams_sha256": hashlib.sha256(
            "\n\n".join(
                inspect.getsource(function)
                for function in (
                    validate_or_write_identity,
                    append_hashed_record,
                    load_hashed_records,
                    _config_lut_path,
                    _load_model,
                    _encode_sample,
                    _selected_samples,
                    _run_model,
                )
            ).encode("utf-8")
        ).hexdigest(),
        "runtime": _runtime_identity(),
    }


def _model_run_identity(
    *,
    study_identity_sha256: str,
    model_name: str,
    device: str,
    model_identity: dict[str, Any],
    evaluator_config_sha256: str,
) -> dict[str, Any]:
    """Bind a model run to its numerical backend and immutable inputs."""

    return {
        "schema_version": "causal-attribution-model-run-v2",
        "study_identity_sha256": study_identity_sha256,
        "model_name": model_name,
        "source_device": device,
        "model": model_identity,
        "evaluator_config_sha256": evaluator_config_sha256,
    }


def _load_model(
    model_name: str,
    entry: dict[str, Any],
    *,
    cache_dir: Path,
    device: str,
):
    repository_slug = "models--" + entry["model"].replace("/", "--")
    snapshot_candidates = (
        cache_dir
        / repository_slug
        / "snapshots"
        / entry["revision"],
        cache_dir
        / "hub"
        / repository_slug
        / "snapshots"
        / entry["revision"],
    )
    snapshot = next(
        (candidate for candidate in snapshot_candidates if candidate.is_dir()),
        None,
    )
    source_reference: str | Path = snapshot or entry["model"]
    tokenizer_reference: str | Path = snapshot or entry["tokenizer"]
    common_kwargs: dict[str, Any] = {
        "local_files_only": True,
    }
    if snapshot is None:
        common_kwargs.update(
            {
                "revision": entry["revision"],
                "cache_dir": cache_dir,
            }
        )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_reference,
        **common_kwargs,
    )
    kwargs: dict[str, Any] = {
        "dtype": torch.float32,
        "low_cpu_mem_usage": True,
        **common_kwargs,
    }
    if device == "mps" and model_name == "llama2":
        kwargs["device_map"] = {"": "mps"}
    model = AutoModelForCausalLM.from_pretrained(
        source_reference,
        **kwargs,
    )
    if not (device == "mps" and model_name == "llama2"):
        model.to(torch.device(device))
    model.eval()
    model.config.use_cache = False
    resolved = (
        entry["revision"]
        if snapshot is not None
        else getattr(model.config, "_commit_hash", None)
    )
    if resolved != entry["revision"]:
        raise ValueError(
            f"{model_name} resolved revision {resolved} does not match protocol"
        )
    if model_name == "gpt2":
        activation_modules = [
            block.mlp.act for block in model.transformer.h
        ]
        exact_activation = lambda values: F.gelu(
            values, approximate="none"
        )
    elif model_name == "llama2":
        if str(model.config.hidden_act).lower() not in {"silu", "swish"}:
            raise ValueError("LLaMA causal study requires native SiLU")
        activation_modules = [
            layer.mlp.act_fn for layer in model.model.layers
        ]
        exact_activation = F.silu
    else:
        raise ValueError(f"unsupported causal attribution model: {model_name}")
    identity = {
        "requested_model": entry["model"],
        "requested_tokenizer": entry["tokenizer"],
        "resolved_revision": resolved,
        "model_config_sha256": hashlib.sha256(
            _canonical_bytes(model.config.to_dict())
        ).hexdigest(),
        "dtype": str(model.dtype),
        "layer_count": len(activation_modules),
        "baseline_activation": entry["baseline_activation"],
        "local_snapshot": (
            str(snapshot.relative_to(PROJECT_ROOT))
            if snapshot is not None
            else None
        ),
        "local_snapshot_identity": (
            {
                name: _sha256(snapshot / name)
                for name in (
                    "config.json",
                    "model.safetensors.index.json",
                    "tokenizer_config.json",
                )
                if (snapshot / name).is_file()
            }
            if snapshot is not None
            else None
        ),
    }
    return model, tokenizer, activation_modules, exact_activation, identity


def _encode_sample(
    tokenizer,
    sample: dict[str, Any],
    *,
    max_length: int,
    truncation_side: str,
    device: str,
) -> dict[str, torch.Tensor]:
    original_side = tokenizer.truncation_side
    try:
        tokenizer.truncation_side = truncation_side
        encoded = tokenizer(
            sample["text"],
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
    finally:
        tokenizer.truncation_side = original_side
    return {
        key: value.to(torch.device(device))
        for key, value in encoded.items()
    }


def _selected_samples(
    cohort: dict[str, Any],
    model: str,
    corpus: str,
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    by_index = {
        int(value["manifest_index"]): value
        for value in manifest["samples"]
    }
    return [
        {
            **by_index[int(selection["sample_index"])],
            "selection": selection,
        }
        for selection in cohort["cells"][f"{model}|{corpus}"]["selected"]
    ]


def _run_model(
    model_name: str,
    protocol: dict[str, Any],
    cohort: dict[str, Any],
    output_dir: Path,
    study_identity_sha256: str,
    *,
    device: str,
    corpora: list[str],
    workers: int,
) -> None:
    entry = protocol["models"][model_name]
    (
        model,
        tokenizer,
        activation_modules,
        exact_activation,
        model_identity,
    ) = _load_model(
        model_name,
        entry,
        cache_dir=_resolve(PROJECT_ROOT, protocol["cache_dir"]),
        device=device,
    )
    config_path = _resolve(PROJECT_ROOT, entry["config"])
    evaluator = CircuitFaithfulHermiteEvaluator.from_files(
        config_path,
        _config_lut_path(config_path),
        workers=workers,
    )
    if int(evaluator.config["budget"]) != int(protocol["budget"]):
        raise ValueError(f"{model_name} evaluator budget mismatch")
    model_identity = _model_run_identity(
        study_identity_sha256=study_identity_sha256,
        model_name=model_name,
        device=device,
        model_identity=model_identity,
        evaluator_config_sha256=_sha256(
            _resolve(PROJECT_ROOT, entry["config"])
        ),
    )
    model_identity_sha256 = validate_or_write_identity(
        output_dir / f"{model_name}-{device}-run-identity.json",
        model_identity,
    )
    try:
        for corpus in corpora:
            corpus_entry = protocol["corpora"][corpus]
            if protocol["source_devices"][model_name][corpus] != device:
                raise ValueError(
                    f"{model_name}|{corpus} source-device mismatch"
                )
            manifest = load_manifest(
                _resolve(PROJECT_ROOT, corpus_entry["manifest"])
            )
            samples = _selected_samples(
                cohort, model_name, corpus, manifest
            )
            records_path = output_dir / f"{model_name}-{corpus}.jsonl"
            records = load_hashed_records(
                records_path,
                run_identity_sha256=model_identity_sha256,
                expected_sample_ids=[
                    sample["sample_id"] for sample in samples
                ],
                expected_schema_version="causal-attribution-record-v2",
            )
            for position in range(len(records), len(samples)):
                sample = samples[position]
                encoded = _encode_sample(
                    tokenizer,
                    sample,
                    max_length=int(protocol["max_length"]),
                    truncation_side=manifest.get(
                        "truncation_side", "right"
                    ),
                    device=device,
                )
                if int(encoded["input_ids"].shape[1]) < 2:
                    raise ValueError(
                        f"selected sample {sample['sample_id']} has no labels"
                    )
                started = time.perf_counter()
                paths = collect_ordered_token_loss_paths(
                    model,
                    encoded,
                    activation_modules=activation_modules,
                    exact_activation=exact_activation,
                    hermite_activation=evaluator.evaluate_tensor,
                )
                label_tokens = tokenizer.convert_ids_to_tokens(
                    paths["label_token_ids"]
                )
                path_schema_version = paths["schema_version"]
                path_payload = {
                    key: value
                    for key, value in paths.items()
                    if key != "schema_version"
                }
                record = {
                    "schema_version": "causal-attribution-record-v2",
                    "path_schema_version": path_schema_version,
                    "model": model_name,
                    "corpus": corpus,
                    "source_device": device,
                    "budget": int(protocol["budget"]),
                    "sample_index": int(sample["manifest_index"]),
                    "sample_id": sample["sample_id"],
                    "text_sha256": sample["text_sha256"],
                    "selection": sample["selection"],
                    "input_ids_sha256": hashlib.sha256(
                        _canonical_bytes(
                            encoded["input_ids"][0]
                            .detach()
                            .to("cpu")
                            .tolist()
                        )
                    ).hexdigest(),
                    "label_tokens": [
                        str(value) for value in label_tokens
                    ],
                    "execution_seconds": time.perf_counter() - started,
                    **path_payload,
                }
                value = append_hashed_record(
                    records_path,
                    record,
                    run_identity_sha256=model_identity_sha256,
                )
                records.append(value)
                print(
                    f"[{model_name}] {corpus} "
                    f"{position + 1}/{len(samples)} "
                    f"{record['execution_seconds']:.1f}s",
                    flush=True,
                )
    finally:
        del model
        if device == "mps":
            torch.mps.empty_cache()


def _all_records(
    protocol: dict[str, Any],
    cohort: dict[str, Any],
    output_dir: Path,
) -> list[dict[str, Any]]:
    records = []
    for model in protocol["models"]:
        for corpus, corpus_entry in protocol["corpora"].items():
            device = protocol["source_devices"][model][corpus]
            identity = json.loads(
                (
                    output_dir
                    / f"{model}-{device}-run-identity.json"
                ).read_text(encoding="utf-8")
            )
            identity_hash = hashlib.sha256(
                _canonical_bytes(identity)
            ).hexdigest()
            manifest = load_manifest(
                _resolve(PROJECT_ROOT, corpus_entry["manifest"])
            )
            samples = _selected_samples(cohort, model, corpus, manifest)
            cell_records = load_hashed_records(
                output_dir / f"{model}-{corpus}.jsonl",
                run_identity_sha256=identity_hash,
                expected_sample_ids=[
                    sample["sample_id"] for sample in samples
                ],
                expected_schema_version="causal-attribution-record-v2",
            )
            if len(cell_records) != len(samples):
                raise ValueError(f"incomplete causal records for {model}|{corpus}")
            records.extend(cell_records)
    return records


def _all_model_identities_exist(
    protocol: dict[str, Any],
    output_dir: Path,
) -> bool:
    identities = {
        (model, device)
        for model, corpora in protocol["source_devices"].items()
        for device in corpora.values()
    }
    return all(
        (output_dir / f"{model}-{device}-run-identity.json").is_file()
        for model, device in identities
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run budget-512 corpus-conditioned token/layer causal attribution"
        )
    )
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--model",
        action="append",
        choices=("gpt2", "llama2"),
        help="Run one model; repeat for both. Default runs both.",
    )
    parser.add_argument(
        "--source-device",
        choices=("cpu", "mps"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Require completed records and rebuild summary only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    protocol_path = Path(args.protocol).resolve()
    protocol, protocol_sha256 = _load_protocol(protocol_path)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort = _build_cohort(PROJECT_ROOT, protocol)
    validate_or_write_identity(output_dir / "cohort.json", cohort)
    identity = _study_identity(
        protocol_path,
        protocol,
        protocol_sha256,
        cohort,
        workers=args.workers,
    )
    identity_sha256 = validate_or_write_identity(
        output_dir / "run_identity.json", identity
    )
    if not args.analyze_only:
        selected_models = args.model or list(protocol["models"])
        groups = []
        for model_name in selected_models:
            for device in sorted(
                set(protocol["source_devices"][model_name].values())
            ):
                corpora = [
                    corpus
                    for corpus, source_device in protocol[
                        "source_devices"
                    ][model_name].items()
                    if source_device == device
                ]
                groups.append((model_name, device, corpora))
        if args.source_device is None:
            for model_name, device, _corpora in groups:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "python_pipeline.formal."
                        "run_causal_attribution_study",
                        "--protocol",
                        str(protocol_path),
                        "--output-dir",
                        str(output_dir),
                        "--workers",
                        str(args.workers),
                        "--model",
                        model_name,
                        "--source-device",
                        device,
                    ],
                    cwd=PROJECT_ROOT,
                    check=True,
                )
        else:
            matching = [
                group
                for group in groups
                if group[1] == args.source_device
            ]
            if not matching:
                raise ValueError(
                    "selected model has no corpus on source device "
                    f"{args.source_device}"
                )
            for model_name, device, corpora in matching:
                _run_model(
                    model_name,
                    protocol,
                    cohort,
                    output_dir,
                    identity_sha256,
                    device=device,
                    corpora=corpora,
                    workers=args.workers,
                )
        if not _all_model_identities_exist(protocol, output_dir):
            print(
                "[Partial] selected model records are complete; "
                "run the remaining model before analysis"
            )
            return 0
    records = _all_records(protocol, cohort, output_dir)
    summary = summarize_causal_attribution(
        records,
        _load_anchors(
            PROJECT_ROOT,
            protocol,
            expected_sha256=identity["population_summary"]["sha256"],
        ),
    )
    summary.update(
        {
            "protocol_sha256": protocol_sha256,
            "run_identity_sha256": identity_sha256,
            "cohort_sha256": hashlib.sha256(
                _canonical_bytes(cohort)
            ).hexdigest(),
            "record_count": len(records),
            "execution_seconds": float(
                sum(row["execution_seconds"] for row in records)
            ),
        }
    )
    (output_dir / "summary.json").write_bytes(_canonical_bytes(summary))
    print(
        f"[Complete] {len(records)} causal records -> "
        f"{output_dir / 'summary.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
