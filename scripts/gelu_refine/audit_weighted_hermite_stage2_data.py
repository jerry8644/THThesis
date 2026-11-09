"""Independent stage-two data audit; stage-one reviewer is kept unchanged.

This reviewer does not import the candidate implementation.  New validation
activations are only computed after candidate_freeze.json exists and are
retained separately, so the design cannot silently learn from this audit.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from safetensors import safe_open
from transformers import GPT2LMHeadModel


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "output/gelu-hermite-remez-proof-benchmark-2026-11-02"
REFERENCE = ROOT / "output/gelu-session-erf-recomputed-2026-10-05-r1/reference"
VALIDATION = ROOT / "output/gelu-u1-strategy-replication-2026-10-27/heldout"
MODEL = ROOT / "YCThesisRepo-macos/src/models/gpt2"
S = 1 << 24


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main(out):
    freeze = out / "candidate_freeze.json"
    assert freeze.is_file(), "Candidate must be frozen before validation capture."
    freeze_before = sha(freeze)
    frozen = json.loads(freeze.read_text())
    plan_path = out / "plan.json"
    plan = json.loads(plan_path.read_text())
    assert plan["new_validation_indices"] == [8, 9, 10, 11]
    assert sha(plan_path) == (out / "plan.sha256").read_text().strip()
    frozen_files = {}
    for name, key in [("plan.json", "plan_sha256"),
                      ("search_raw/results.json", "raw_search_sha256"),
                      ("checks/curve_check.json", "curve_check_sha256")]:
        assert sha(out / name) == frozen[key], f"Frozen evidence mismatch: {name}"
        frozen_files[name] = frozen[key]
    for name, hashes in frozen["tables"].items():
        for suffix, key in [("bin", "table_sha256"), ("json", "metadata_sha256")]:
            path = out / "tables" / f"{name}.{suffix}"
            assert sha(path) == hashes[key], f"Frozen table mismatch: {path.name}"
            frozen_files[str(path.relative_to(out))] = hashes[key]
    assert frozen_files
    review = out / "data_review"
    review.mkdir(exist_ok=False)
    started = datetime.now(ZoneInfo("Asia/Taipei")).isoformat()

    manifest = json.loads((REFERENCE / "manifest.json").read_text())
    for name, digest in manifest["model_files"].items():
        assert sha(MODEL / name) == digest, name
    tokens = json.loads((VALIDATION / "token_ids.json").read_text())
    train_tokens = json.loads((REFERENCE / "token_ids.json").read_text())
    all_full_length = [i for i, ids in enumerate(tokens) if len(ids) == 64]
    chosen = all_full_length[4:8]
    assert chosen == [8, 9, 10, 11]
    train_set = {tuple(ids) for ids in train_tokens} | {tuple(tokens[i]) for i in all_full_length[:4]}
    assert all(tuple(tokens[i]) not in train_set for i in chosen)

    # GPT-2 Conv1D stores [input channel, output channel], unlike nn.Linear.
    with safe_open(MODEL / "model.safetensors", framework="np") as f:
        keys = list(f.keys())
        weights = np.stack([
            f.get_tensor(next(k for k in keys if k.endswith(f"h.{i}.mlp.c_proj.weight")))
            for i in range(12)
        ])
    assert weights.shape == (12, 3072, 768)
    assert weights.dtype == np.float32
    abs_weights = np.abs(weights.astype(np.float64))
    sums = abs_weights.sum(axis=2)
    maxima = abs_weights.max(axis=2)
    squares = (weights.astype(np.float64) ** 2).sum(axis=2)
    source_data = out if (out / "weight_norms.npz").is_file() else out.parent
    main_norms = np.load(source_data / "weight_norms.npz")
    assert np.array_equal(sums, main_norms["sumabs"])
    assert np.array_equal(maxima, main_norms["maxabs"])
    assert np.array_equal(squares, main_norms["sumsq"])

    old = np.load(SOURCE / "selected_inputs.npz")
    all_old = np.load(SOURCE / "all_layer_inputs.npz")
    rawflat = np.concatenate([all_old[f"layer_{i}"].reshape(-1) for i in range(12)])
    old_indices = old["flattened_indices"]
    assert np.array_equal(rawflat[old_indices].astype(np.float64), old["raw"])
    assert np.array_equal(np.rint(old["raw"] * S).astype(np.int64), old["quantized"])
    training = dict(
        flattened_indices=old_indices,
        layer=old_indices // (64 * 3072),
        token=(old_indices % (64 * 3072)) // 3072,
        channel=old_indices % 3072,
        raw=old["raw"], quantized=old["quantized"],
    )
    training["weight_sum_abs"] = sums[training["layer"], training["channel"]]
    training["weight_max_abs"] = maxima[training["layer"], training["channel"]]
    main_train = np.load(out / "datasets/train.npz")
    for key in ["flattened_indices", "layer", "token", "channel", "raw", "quantized"]:
        assert np.array_equal(training[key], main_train[key]), f"Training mapping mismatch: {key}"
    assert np.array_equal(training["weight_sum_abs"], main_train["sumabs"])
    assert np.array_equal(training["weight_max_abs"], main_train["maxabs"])
    np.savez_compressed(review / "training_mapping.npz", **training)

    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__ == manifest["torch"]
    model = GPT2LMHeadModel.from_pretrained(
        MODEL, local_files_only=True, attn_implementation="eager"
    ).eval()
    model.requires_grad_(False)
    captured = {}
    handles = []
    for layer, block in enumerate(model.transformer.h):
        block.mlp.act = torch.nn.GELU(approximate="none")
        assert np.array_equal(block.mlp.c_proj.weight.detach().numpy(), weights[layer])

        def capture(module, args, output, layer=layer):
            captured[layer] = args[0].detach().numpy().copy()

        handles.append(block.mlp.act.register_forward_hook(capture))

    records = []
    for index in chosen:
        ids = torch.tensor([tokens[index]])
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        assert all(captured[i].shape == (1, 64, 3072) for i in range(12))
        flat = np.concatenate([captured[i].reshape(-1) for i in range(12)])
        eligible = np.flatnonzero((flat >= -4) & (flat <= 2))
        selected = eligible[np.linspace(0, len(eligible) - 1, 16384, dtype=np.int64)]
        assert len(np.unique(selected)) == 16384
        layer = selected // (64 * 3072)
        channel = selected % 3072
        raw = flat[selected].astype(np.float64)
        actual = np.load(out / "datasets" / f"validation_{index:04d}.npz")
        actual_all = np.load(out / "datasets" / f"validation_{index:04d}_all_layers.npz")
        for i in range(12):
            assert np.array_equal(captured[i], actual_all[f"layer_{i}"]), f"Layer capture mismatch: {index}/{i}"
        independent = dict(flattened_indices=selected, layer=layer,
                           token=(selected % (64 * 3072)) // 3072,
                           channel=channel, raw=raw,
                           quantized=np.rint(raw * S).astype(np.int64),
                           sumabs=sums[layer, channel], maxabs=maxima[layer, channel],
                           sumsq=squares[layer, channel])
        for key, value in independent.items():
            assert np.array_equal(value, actual[key]), f"Validation mapping mismatch: {index}/{key}"
        path = review / f"validation_{index:02d}.npz"
        np.savez_compressed(
            path, flattened_indices=selected, layer=layer,
            token=(selected % (64 * 3072)) // 3072,
            channel=channel, raw=raw,
            quantized=np.rint(raw * S).astype(np.int64),
            weight_sum_abs=sums[layer, channel], weight_max_abs=maxima[layer, channel],
        )
        records.append(dict(index=index, input_count=len(selected), eligible_count=len(eligible),
                            filename=path.name, sha256=sha(path),
                            full_layer_capture_bitwise_identical=True,
                            selected_inputs_mapping_and_weight_factors_identical=True))
        print(f"Independent validation input capture {index}: 16384 pairs", flush=True)
    for handle in handles:
        handle.remove()
    assert sha(freeze) == freeze_before, "Frozen candidate changed during validation."
    for name, digest in frozen_files.items():
        assert sha(out / name) == digest, f"Frozen table changed during validation: {name}"
    save(review / "capture_review.json", dict(
        started_at=started, completed_at=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
        candidate_freeze_sha256=freeze_before, model_files=manifest["model_files"],
        candidate_files_verified_before_and_after=frozen_files,
        validation_token_file_sha256=sha(VALIDATION / "token_ids.json"),
        selected_validation_indices=chosen, no_full_token_sequence_overlap_with_search_or_stage_one=True,
        training_mapping_exact=True, all_weight_norms_match_main_archive=True,
        weight_shape=list(weights.shape), weight_dtype=str(weights.dtype),
        mapping="B[j,i]=stored_c_proj_weight[i,j]; s_i=sum_j(abs(B[j,i]))",
        original_B_no_new_weight_quantization=True,
        validation_was_used_in_prior_research=True, current_candidate_not_tuned_on_validation=True,
        records=records, script_sha256=sha(Path(__file__)),
        limitations=["Four validation paragraphs only, not all validation data.",
                     "This captures data only; no proof or PPL benchmark."]
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output.resolve())
