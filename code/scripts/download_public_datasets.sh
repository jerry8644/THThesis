#!/usr/bin/env bash
# Download public gait datasets for formal evaluation
# DUO-GAIT: 16 subjects, 9 IMUs (incl. lower back), 128 Hz, Zenodo 7547066
# Kuopio: 51 subjects, pelvis IMU + GRF, Zenodo 10559504

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$REPO_ROOT/data/public_datasets"
mkdir -p "$DATA_DIR/duo_gait" "$DATA_DIR/kuopio"

echo "=== [1/2] DUO-GAIT (Zenodo 7547066) ==="
DUO_DIR="$DATA_DIR/duo_gait"
if [ -d "$DUO_DIR/data" ] || [ -d "$DUO_DIR/raw" ]; then
    echo "  Already extracted."
else
    DUO_ZIP="$DUO_DIR/duo_gait_all.zip"
    [ -f "$DUO_ZIP" ] || \
        curl -L --retry 3 --max-time 600 -o "$DUO_ZIP" \
        "https://zenodo.org/api/records/7547066/files-archive" || \
        echo "  WARNING: download failed. Visit https://zenodo.org/records/7547066"
    [ -f "$DUO_ZIP" ] && (cd "$DUO_DIR" && unzip -o -q "$DUO_ZIP" && echo "  Extracted.")
fi

echo "=== [2/2] Kuopio Gait Dataset (Zenodo 10559504) ==="
KUO_DIR="$DATA_DIR/kuopio"
if [ "$(ls -A "$KUO_DIR" 2>/dev/null | head -1)" ]; then
    echo "  Already has files."
else
    KUO_ZIP="$KUO_DIR/kuopio_gait_all.zip"
    [ -f "$KUO_ZIP" ] || \
        curl -L --retry 3 --max-time 1200 -o "$KUO_ZIP" \
        "https://zenodo.org/api/records/10559504/files-archive" || \
        echo "  WARNING: download failed. Visit https://zenodo.org/records/10559504"
    [ -f "$KUO_ZIP" ] && (cd "$KUO_DIR" && unzip -o -q "$KUO_ZIP" && echo "  Extracted.")
fi

echo "=== Done. Data dir: $DATA_DIR ==="
