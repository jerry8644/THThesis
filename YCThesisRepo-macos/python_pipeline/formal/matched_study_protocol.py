"""Protocol identity and validation for the matched Hermite study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "matched-hermite-study-protocol-v1"
EXPECTED_BUDGETS = [512, 8192, 32768]
STAGES = (
    "prepare",
    "controlled_activation",
    "model_evaluation",
    "factorial_mlp",
    "signed_bias",
    "proof_cost",
    "budget_frontier",
    "assemble",
)


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def protocol_sha256(protocol: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(protocol)).hexdigest()


def load_protocol(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    protocol = json.loads(source.read_text(encoding="utf-8"))
    validate_protocol(protocol)
    return protocol


def _required_mapping(protocol: dict[str, Any], key: str) -> dict[str, Any]:
    value = protocol.get(key)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"protocol {key} must be a non-empty object")
    return value


def validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"protocol schema_version must be {SCHEMA_VERSION}"
        )
    if not isinstance(protocol.get("study_id"), str) or not protocol[
        "study_id"
    ]:
        raise ValueError("protocol study_id must be a non-empty string")
    stages = protocol.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("protocol stages must be a non-empty list")
    if len(set(stages)) != len(stages):
        raise ValueError("protocol stages must not contain duplicates")
    unknown = sorted(set(stages) - set(STAGES))
    if unknown:
        raise ValueError(f"protocol contains unknown stages: {unknown}")
    if protocol.get("budgets") != EXPECTED_BUDGETS:
        raise ValueError(
            "protocol budgets must be exactly 512, 8192, and 32768"
        )
    if protocol.get("model_precision") != "fp32":
        raise ValueError("protocol model_precision must be fp32")
    if int(protocol.get("max_length", 0)) != 64:
        raise ValueError("protocol max_length must be 64")
    models = _required_mapping(protocol, "models")
    if set(models) != {"gpt2", "llama2"}:
        raise ValueError("protocol models must be gpt2 and llama2")
    for model_id, entry in models.items():
        if not isinstance(entry, dict):
            raise ValueError(f"protocol model {model_id} must be an object")
        for key in ("model", "tokenizer"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError(
                    f"protocol model {model_id} requires {key}"
                )
    production_model_settings = protocol.get("model_evaluation", {})
    production_model_run = bool(
        production_model_settings.get("execute_gpt2")
        or production_model_settings.get("llama_sources")
    )
    if production_model_run:
        for model_id, entry in models.items():
            for key in ("model_revision", "tokenizer_revision"):
                if not isinstance(entry.get(key), str) or not entry[key]:
                    raise ValueError(
                        f"production model {model_id} requires {key}"
                    )
    corpora = _required_mapping(protocol, "corpora")
    if set(corpora) != {"wikitext2", "lambada1000", "ptb1000"}:
        raise ValueError(
            "protocol corpora must be wikitext2, lambada1000, and ptb1000"
        )
    for corpus_id, entry in corpora.items():
        if not isinstance(entry, dict) or not isinstance(
            entry.get("manifest"), str
        ):
            raise ValueError(
                f"protocol corpus {corpus_id} requires manifest"
            )
        if production_model_run and not isinstance(
            entry.get("manifest_sha256"), str
        ):
            raise ValueError(
                f"production corpus {corpus_id} requires manifest_sha256"
            )
    if production_model_run:
        metrics = _required_mapping(protocol, "metrics")
        if metrics.get("kl_precision") != "fp64":
            raise ValueError("production metrics kl_precision must be fp64")
        if metrics.get("nll_aggregation") != "token_weighted":
            raise ValueError(
                "production metrics nll_aggregation must be token_weighted"
            )
        llama_sources = production_model_settings.get("llama_sources", {})
        if llama_sources and set(llama_sources) != set(corpora):
            raise ValueError(
                "production LLaMA sources must cover all protocol corpora"
            )
        signed_sources = production_model_settings.get(
            "signed_activation_sources", {}
        )
        if llama_sources and set(signed_sources) != set(corpora):
            raise ValueError(
                "production LLaMA signed activation sources must cover "
                "all protocol corpora"
            )
        if llama_sources:
            signed_sampling = production_model_settings.get(
                "signed_activation_sampling", {}
            )
            if (
                signed_sampling.get("method")
                != "deterministic evenly spaced activation positions per layer"
                or int(
                    signed_sampling.get(
                        "values_per_layer_per_sample", 0
                    )
                )
                <= 0
            ):
                raise ValueError(
                    "production signed activation sampling must declare "
                    "its deterministic method and positive sample count"
                )
    controlled = _required_mapping(protocol, "controlled_activation")
    if controlled.get("domain") != [-128, 128]:
        raise ValueError(
            "controlled activation domain must be [-128, 128]"
        )
    if int(controlled.get("grid_points", 0)) <= 0:
        raise ValueError(
            "controlled activation grid_points must be positive"
        )
    factorial = _required_mapping(protocol, "factorial_mlp")
    if not isinstance(factorial.get("seeds"), list) or not factorial["seeds"]:
        raise ValueError("factorial_mlp seeds must be a non-empty list")
    if int(factorial.get("input_count", 0)) <= 0:
        raise ValueError("factorial_mlp input_count must be positive")
    signed_bias = protocol.get("signed_bias", {})
    near_zero_delta_nll = signed_bias.get(
        "near_zero_delta_nll", 1e-6
    )
    if (
        not isinstance(near_zero_delta_nll, (int, float))
        or near_zero_delta_nll < 0
    ):
        raise ValueError(
            "signed_bias near_zero_delta_nll must be non-negative"
        )
    up_branch = protocol.get("up_branch", {})
    if up_branch.get("mode") == "real_trace":
        captures = up_branch.get("captures")
        if captures is None:
            captures = {up_branch.get("corpus_id"): up_branch}
        if not isinstance(captures, dict) or set(captures) != set(corpora):
            raise ValueError(
                "production real up-branch captures must cover every corpus"
            )
        for corpus_id, capture in captures.items():
            if (
                capture.get("corpus_id") != corpus_id
                or int(capture.get("sample_count", 0)) <= 0
                or int(
                    capture.get("values_per_layer_per_sample", 0)
                )
                <= 0
                or capture.get("sampling")
                != (
                    "deterministic evenly spaced activation positions "
                    "per layer"
                )
                or not isinstance(capture.get("trace_path"), str)
            ):
                raise ValueError(
                    "real up-branch capture must declare corpus, trace, "
                    "sample count, sampling method, and values per layer"
                )
    proof = _required_mapping(protocol, "proof_cost")
    if proof.get("layout") != "packed4":
        raise ValueError("proof_cost layout must be packed4")
    if int(proof.get("warm_repetitions", 0)) != 5:
        raise ValueError("proof_cost warm_repetitions must be 5")
    proof_mode = proof.get("mode", "fixture")
    if proof_mode not in {"fixture", "production"}:
        raise ValueError("proof_cost mode must be fixture or production")
    if proof_mode == "production" and int(
        proof.get("input_count", 0)
    ) <= 0:
        raise ValueError(
            "production proof_cost input_count must be positive"
        )
