#!/bin/zsh

setup_file="${(%):-%x}"
export YC_THESIS_MACOS_ROOT="${setup_file:A:h:h}"

source "$YC_THESIS_MACOS_ROOT/.venv/bin/activate"
export CARGO_HOME="$YC_THESIS_MACOS_ROOT/macos/.cargo"
export RUSTUP_HOME="$YC_THESIS_MACOS_ROOT/macos/.rustup"
export PATH="$CARGO_HOME/bin:$PATH"

cd "$YC_THESIS_MACOS_ROOT"
unset setup_file
