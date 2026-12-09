import hashlib
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import tarfile
from io import BytesIO

from activation_inputs.quantization import _quantize_half_away_from_zero, collect_input_integers


_ROOT = Path(__file__).resolve().parent
_REFERENCE = _ROOT.parents[3] / "reference"
_REVISION = "63b9c68960f3ca84026d89428dd6d8129e930d53"
_YC_CASE = (
    _REFERENCE / "zk-gelu-research-hermiteLUT-main/zktorch_experiment/bundle"
    / "experiments/wikitext2_sample120_layer2_gelu"
)
_MODEL = _YC_CASE / "gelu_layer0_1x256x768.onnx"
_INPUT = _YC_CASE / "wikitext2_sample120_layer2_gelu_input.json"
SOURCE = "yc_zktorch_sample120_layer2"
_SCALE = 256
_WIDTH = 768
_TABLE_ROWS = 32768
_CHALLENGE_SIZE = 100663424


def build_official_worker(scratch):
    """Build the same pinned upstream binary and fold feature as the YC experiment."""
    archive = subprocess.check_output(
        ["git", "-C", _REFERENCE / "zk-torch", "archive", _REVISION], stderr=subprocess.PIPE,
    )
    source = scratch / "zk-torch-source"
    source.mkdir()
    with tarfile.open(fileobj=BytesIO(archive)) as bundle:
        bundle.extractall(source, filter="data")
    copyfile(_ROOT / "official.Cargo.lock", source / "Cargo.lock")
    target = Path(os.environ.get("CARGO_TARGET_DIR", _ROOT / "target/official")).resolve()
    result = subprocess.run(
        ["cargo", "+nightly", "build", "--locked", "--release", "--bin", "zk_torch", "--features", "fold"],
        cwd=source, env={**os.environ, "CARGO_TARGET_DIR": str(target)}, capture_output=True, text=True,
    )
    if result.returncode:
        errors = [line for line in result.stderr.splitlines() if line.startswith("error")]
        raise RuntimeError(errors[-1] if errors else "the official zkTorch fold build failed")
    return target / "release/zk_torch"


def load_yc_inputs(config):
    if config["model"] != "gpt2" or config["input_source"]["token_count"] != 64:
        raise ValueError("the YC reference requires GPT-2 and all 64 tokens from layer 2")
    values, = json.loads(_INPUT.read_bytes())["input_data"]
    if len(values) != 64 * 3072:
        raise ValueError("the YC reference input must contain 196,608 values")
    return {
        "schema_version": 1, "model": "gpt2", "activation": "gelu",
        "input_source": {"dataset": "wikitext2_test", "sample_index": 120, "layer": 2},
        "tokens": [
            {"position": index, "layers": [{"layer": 2, "values": values[offset:offset + 3072]}]}
            for index, offset in enumerate(range(0, len(values), 3072))
        ],
    }


def prepare_official_inputs(directory, config, inputs):
    settings = config["framework"]
    if (settings["input_scale"], settings["output_scale"], settings["input_range"]) != (_SCALE, _SCALE, [-64, 64]):
        raise ValueError("the official YC sf8 configuration requires scales 256 and input range [-64, 64)")
    if inputs["activation"] != "gelu":
        raise ValueError("the YC zkTorch proof covers GELU")
    quantized = collect_input_integers(_quantize_half_away_from_zero(inputs, settings))
    if not quantized or len(quantized) % _WIDTH or any(not -16384 <= x < 16384 for x in quantized):
        raise ValueError("zkTorch requires complete groups of 768 inputs within the YC sf8 table range")

    groups = len(quantized) // _WIDTH
    model_path = directory / "zktorch.onnx"
    input_path = directory / "zktorch-input.json"
    if config["input_source"]["dataset"] == SOURCE:
        copyfile(_MODEL, model_path)
        copyfile(_INPUT, input_path)
    else:
        _resize_gelu_model(model_path, groups)
        values = [x for token in inputs["tokens"] for layer in token["layers"] for x in layer["values"]]
        input_path.write_text(json.dumps({"input_data": [values]}, allow_nan=False), encoding="utf-8")

    request = {
        "upstream_revision": _REVISION, "features": ["fold"], "shape": [1, groups, _WIDTH],
        "model_path": model_path.name, "model_sha256": _sha256(model_path),
        "input_path": input_path.name, "input_sha256": _sha256(input_path),
        "scale_factor_log": 8, "cq_range_log": 15, "cq_range_lower_log": 14,
        "pow_len_log": 18, "loaded_pow_len_log": 18,
    }
    layout = {
        "schema_version": 1, "framework": "zktorch", "input_count": len(quantized),
        "tables": {"direct_map": {"rows": _TABLE_ROWS, "columns": 2}},
        "capacity": {
            "native_lookup_rows": _TABLE_ROWS, "cq2_group_capacity": 1024, "input_groups": groups,
            "padded_groups": 1 << (groups - 1).bit_length(), "k": None,
        },
    }
    return request, layout


def _resize_gelu_model(destination, groups):
    try:
        import onnx
    except ImportError as error:
        raise RuntimeError("install onnx to run the official GELU proof with your own captured inputs") from error
    model = onnx.load(_MODEL)
    for tensor in (*model.graph.input, *model.graph.output):
        tensor.type.tensor_type.shape.dim[1].dim_value = groups
    onnx.save(model, destination)


class FoldWorker:
    def __init__(self, executable, setup, threads):
        self.executable = executable
        self.directory = setup["directory"]
        self.workspace = self.directory.with_suffix(".fold")
        self.workspace.mkdir()
        self.threads = threads
        challenge = setup["params"]
        if challenge.stat().st_size != _CHALLENGE_SIZE or _sha256(challenge) != setup["params_sha256"]:
            raise ValueError("zkTorch requires a matching YC-format challenge_0018 file and SHA-256")
        copyfile(challenge, self.directory / "params.bin")
        for name in ("params.bin", "zktorch.onnx", "zktorch-input.json"):
            (self.workspace / name).symlink_to(self.directory / name)
        self.ready = {
            "k": None, "usable_rows": None, "keys_reused": False,
            "keys": {"backend": f"zk-torch-fold-{_REVISION}", "params_sha256": setup["params_sha256"]},
            "circuit_statistics": setup["layout"]["capacity"].copy(),
        }

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def receive(self):
        return self.ready

    def round(self, sequence):
        name = f"round-{sequence:03}"
        stage = self.workspace / name
        stage.mkdir()
        config_path = stage / "config.yaml"
        config_path.write_text(json.dumps(_yc_config(name), indent=2), encoding="utf-8")
        log = stage / "zk_torch.log"
        with log.open("w", encoding="utf-8") as file:
            process = subprocess.run(
                [self.executable, config_path.relative_to(self.workspace)], cwd=self.workspace,
                env={**os.environ, "RUST_LOG": "debug", "RAYON_NUM_THREADS": str(self.threads)},
                stdout=file, stderr=subprocess.STDOUT,
            )
        output = log.read_text(encoding="utf-8")
        if process.returncode or "Is verification successful? true" not in output:
            lines = [line for line in output.splitlines() if "CQ Error:" in line or "panicked at" in line]
            raise RuntimeError(lines[-1] if lines else "the official zkTorch verifier did not report success")
        proof_name = f"proof-{sequence:03}.bin"
        final_proof = stage / "final-proof.bin"
        if not final_proof.stat().st_size:
            raise RuntimeError("the official zkTorch executable did not emit a final proof")
        copyfile(final_proof, self.directory / proof_name)
        metrics = {
            "setup_encode_time": _timing(output, "setup and encode models"),
            "proving_time": _timing(output, "prove"),
            "verification_time": _timing(output, "verify"),
        }
        artifacts = (
            "config.yaml", "zk_torch.log", "model-encoded.bin", "inputs-encoded.bin", "outputs-encoded.bin",
            "proofs.bin", "accumulated-proofs.bin", "final-proof.bin",
        )
        saved_hashes = {f"{name}/{item}": _sha256(stage / item) for item in artifacts}
        saved = self.directory / name
        saved.mkdir()
        for item in artifacts:
            (stage / item).rename(saved / item)
        return {
            "proof": proof_name, "proof_sha256": _sha256(self.directory / proof_name), "proof_size": (saved / "final-proof.bin").stat().st_size,
            "raw_proof_size": (saved / "proofs.bin").stat().st_size, "sequence": sequence,
            "verified": True, "files_sha256": saved_hashes, **metrics,
        }


def _yc_config(artifacts):
    verifier = {
        "enc_model_path": f"{artifacts}/model-encoded.bin", "enc_input_path": f"{artifacts}/inputs-encoded.bin",
        "enc_output_path": f"{artifacts}/outputs-encoded.bin", "proof_path": f"{artifacts}/proofs.bin",
    }
    return {
        "task": "gelu_wikitext2_sample120_layer2_sf8",
        "onnx": {"model_path": "zktorch.onnx", "input_path": "zktorch-input.json"},
        "ptau": {"ptau_path": "params.bin", "pow_len_log": 18, "loaded_pow_len_log": 18},
        "sf": {"scale_factor_log": 8, "cq_range_log": 15, "cq_range_lower_log": 14},
        "prover": {
            **verifier, "model_path": "model.bin", "setup_path": "setup.bin",
            "acc_proof_path": f"{artifacts}/accumulated-proofs.bin", "final_proof_path": f"{artifacts}/final-proof.bin",
            "enable_layer_setup": True,
        },
        "verifier": verifier,
    }


def _timing(output, label):
    matches = re.findall(rf"\|\s+([0-9.]+)s to {re.escape(label)}\s*$", output, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f"zkTorch timing missing or ambiguous: {label}")
    return float(matches[0])


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
