#!/bin/bash
# Compute evaluation metrics (accuracy / F1 / relative accuracy / answer
# correctness) from the generated answers produced by scripts/eval_generate.sh.
# Results are written to exp/{model}_{temp}/{dataset}/result_gpt.json etc.
#
# Env vars:
#   MODEL_DIR     Model dir relative to ./Models (default: M2TQ-vq-pall4-tunevis-twos2-try1-align-from23)
#   CHECKPOINTS   Space-separated checkpoint steps (default: 950)
#   DATASETS      Space-separated datasets (default: dataset_a dataset_b dataset_mcq100 dataset_mcq250)
#   TEMP          Decoding temperature used during generation (default: 0.01)
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL_DIR="${MODEL_DIR:-M2TQ-vq-pall4-tunevis-twos2-try1-align-from23}"
CHECKPOINTS="${CHECKPOINTS:-950}"
DATASETS="${DATASETS:-dataset_a dataset_b dataset_mcq100 dataset_mcq250}"
TEMP="${TEMP:-0.01}"

for step in $CHECKPOINTS; do
    for dataset in $DATASETS; do
        echo ">>> Evaluating: $MODEL_DIR/checkpoint-${step}_${TEMP} on $dataset"
        python3 -m evaluation.evaluate_tsmllm_models \
            --model "$MODEL_DIR/checkpoint-${step}_${TEMP}" \
            --dataset "$dataset"
    done
done

# Aggregate reasoning results across dataset_a and dataset_b (Table 2 of the paper).
FIRST_STEP=$(echo $CHECKPOINTS | awk '{print $1}')
echo ">>> Aggregating reasoning results"
python3 -m evaluation.merge_reason --model "$MODEL_DIR/checkpoint-${FIRST_STEP}_${TEMP}"
