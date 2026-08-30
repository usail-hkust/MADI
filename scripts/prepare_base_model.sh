#!/bin/bash
# Prepare the MADI base model directory:
#   Qwen2.5-VL-7B-Instruct weights + the custom MADI model code in ./model
#
# Usage:
#   bash scripts/prepare_base_model.sh
#
# Env vars:
#   HF_MODEL_ID   Hugging Face model id (default: Qwen/Qwen2.5-VL-7B-Instruct)
#   LOCAL_SRC     If set, copy weights from this local directory instead of downloading
#   OUT_DIR       Output directory (default: <repo>/Models/Qwen25-VL-7B-Instruct-for-MADI)
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_MODEL_ID="${HF_MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/Models/Qwen25-VL-7B-Instruct-for-MADI}"

mkdir -p "$OUT_DIR"

if [ ! -f "$OUT_DIR/config.json" ] || [ ! -d "$OUT_DIR" ]; then
    if [ -n "${LOCAL_SRC:-}" ]; then
        echo "Copying weights from $LOCAL_SRC ..."
        cp -r "$LOCAL_SRC/." "$OUT_DIR/"
    else
        echo "Downloading $HF_MODEL_ID ..."
        python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$HF_MODEL_ID", local_dir="$OUT_DIR")
EOF
    fi
else
    echo "Weights already present in $OUT_DIR, skipping download."
fi

echo "Overlaying the custom MADI model code ..."
cp -v "$REPO_ROOT"/model/*.py "$OUT_DIR"/
cp -v "$REPO_ROOT"/model/*.json "$OUT_DIR"/
echo "Done: $OUT_DIR"
