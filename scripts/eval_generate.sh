#!/bin/bash
# Generate answers for MADI checkpoints on the evaluation datasets with DeepSpeed.
# Answers are written to exp/{model}_{temp}/{dataset}/generated_answer_*.json.
#
# Env vars:
#   MODEL_DIR     Model dir relative to ./Models (default: M2TQ-vq-pall4-tunevis-twos2-try1-align-from23)
#   CHECKPOINTS   Space-separated checkpoint steps (default: 950, the paper's checkpoint)
#   DATASETS      Space-separated datasets (default: dataset_a dataset_b dataset_mcq100 dataset_mcq250)
#   NUM_GPUS      Number of GPUs (default: 4)
#   TEMP          Decoding temperature (default: 0.01, matching the paper)
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL_DIR="${MODEL_DIR:-M2TQ-vq-pall4-tunevis-twos2-try1-align-from23}"
CHECKPOINTS="${CHECKPOINTS:-950}"
DATASETS="${DATASETS:-dataset_a dataset_b dataset_mcq100 dataset_mcq250}"
NUM_GPUS="${NUM_GPUS:-4}"
TEMP="${TEMP:-0.01}"
MASTER_PORT="${MASTER_PORT:-12347}"

for step in $CHECKPOINTS; do
    for dataset in $DATASETS; do
        echo ">>> Generating: $MODEL_DIR/checkpoint-$step on $dataset (temp=$TEMP)"
        deepspeed --num_gpus "$NUM_GPUS" --master_port "$MASTER_PORT" \
            chatts/utils/inference_tsmllm_deepspeed.py \
            --model "$MODEL_DIR/checkpoint-$step" \
            --dataset "$dataset" \
            --temp "$TEMP"
    done
done
