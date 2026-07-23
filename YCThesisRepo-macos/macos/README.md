# macOS Environment

這個資料夾是 Jerry 的 macOS 版本。來源交接 repo 保持不變：

```text
/Users/jerry/Desktop/THThesis/zk-gelu-research-handover
```

工作副本：

```text
/Users/jerry/Desktop/THThesis/YCThesisRepo-macos
```

## Python

環境使用 Homebrew Python 3.11，虛擬環境放在工作副本 root 的 `.venv/`：

```bash
cd /Users/jerry/Desktop/THThesis/YCThesisRepo-macos
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r macos/requirements.txt
python -m pip check
```

每次開啟新 terminal：

```bash
source /Users/jerry/Desktop/THThesis/YCThesisRepo-macos/macos/activate.zsh
```

這會同時啟用 Python `.venv`、repository-local Rust，並切換到工作副本 root。

## Rust / Halo2

Rust 不屬於 Python venv。為避免修改全域環境，本副本將 Rust toolchain 放在 `macos/.cargo/` 與 `macos/.rustup/`：

```bash
cd /Users/jerry/Desktop/THThesis/YCThesisRepo-macos
export CARGO_HOME="$PWD/macos/.cargo"
export RUSTUP_HOME="$PWD/macos/.rustup"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
  sh -s -- -y --profile minimal --no-modify-path
export PATH="$CARGO_HOME/bin:$PATH"
cargo test --release --manifest-path rust_halo2/Cargo.toml
```

macOS 可直接使用 `config.wsl.json`，因為 artifact paths 是 POSIX-style relative paths，不需要 WSL 或 PowerShell 同步腳本。

## Smoke Test

```bash
cd /Users/jerry/Desktop/THThesis/YCThesisRepo-macos
source .venv/bin/activate

python python_pipeline/formal/gen_gelu_params.py \
  --config canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.windows.json \
  --output macos/artifacts/budget512/lut.json

python python_pipeline/formal/gen_witness_remainder.py \
  --config canonical_experiments/extreme_wikitext2_sample120_layer2_hermite_erf_budget512/config.windows.json \
  --lut macos/artifacts/budget512/lut.json \
  --limit 1000 \
  --output macos/artifacts/budget512/witness.json \
  --metadata-output macos/artifacts/budget512/approximation_metadata.json

export CARGO_HOME="$PWD/macos/.cargo"
export RUSTUP_HOME="$PWD/macos/.rustup"
export PATH="$CARGO_HOME/bin:$PATH"

cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin production_prover_packed16 -- \
  macos/configs/budget512-smoke.json \
  macos/artifacts/budget512/proof_packed16

cargo run --release --manifest-path rust_halo2/Cargo.toml \
  --bin production_verify_packed16 -- \
  macos/configs/budget512-smoke.json \
  macos/artifacts/budget512/proof_packed16
```
