#!/bin/bash
# Two-stage training of MADI (the model used for the paper's main results,
# exp name "M2TQ-vq-pall4-tunevis-twos2-try1-align-from23").
#
# Stage 1 (warmup): the LLM backbone is frozen and only the newly introduced
#   alignment / disentangled-interaction modules are trained (230 steps).
# Stage 2: all parameters are unfrozen for full fine-tuning. The paper trains
#   1200 steps and reports checkpoint-950 (selected by evaluation every 50 steps).
#
# Before running:
#   1. bash scripts/prepare_base_model.sh   (prepare the base model directory)
#   2. Put the training data in ./data (see data/README.md).
#
# Env vars:
#   NUM_GPUS     Number of GPUs (default: 4, matching the paper)
#   BASE_MODEL   Base model dir (default: ./Models/Qwen25-VL-7B-Instruct-for-MADI)
#   STAGE1_OUT   Stage-1 output dir (default: ./Models/M2TQ-vq-pall4-twos1-try1-align)
#   STAGE2_OUT   Stage-2 output dir (default: ./Models/M2TQ-vq-pall4-tunevis-twos2-try1-align-from23)
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

NUM_GPUS="${NUM_GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-19901}"
BASE_MODEL="${BASE_MODEL:-$REPO_ROOT/Models/Qwen25-VL-7B-Instruct-for-MADI}"
STAGE1_OUT="${STAGE1_OUT:-$REPO_ROOT/Models/M2TQ-vq-pall4-twos1-try1-align}"
STAGE2_OUT="${STAGE2_OUT:-$REPO_ROOT/Models/M2TQ-vq-pall4-tunevis-twos2-try1-align-from23}"

echo "=========================================="
echo "Stage 1/2: warmup with frozen LLM (230 steps)"
echo "=========================================="
NCCL_DEBUG=WARN DEEPSPEED_TIMEOUT=12000 deepspeed --num_gpus "$NUM_GPUS" --master_port="$MASTER_PORT" src/train.py \
    --deepspeed ds_config/ds_config_mmtsqa_new_smaller_smaller_longer.json \
    --stage sft \
    --model_name_or_path "$BASE_MODEL" \
    --dataset "align_256,ift" \
    --interleave_probs "0.9,0.1" \
    --do_train \
    --mix_strategy "interleave_over" \
    --template "mmtsr" \
    --finetuning_type full \
    --output_dir "$STAGE1_OUT" \
    --overwrite_output_dir \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 128 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --save_steps 23 \
    --learning_rate 1e-5 \
    --warmup_ratio 0.02 \
    --num_train_epochs 0 \
    --max_steps 230 \
    --plot_loss \
    --fp16 \
    --save_only_model \
    --save_safetensors False \
    --trust_remote_code True \
    --cutoff_len 12000 \
    --preprocessing_num_workers 1 \
    --preprocessing_batch_size 1 \
    --dataloader_num_workers 32 \
    --ddp_find_unused_parameters false \
    --ddp_timeout 7200000 \
    --freeze_language_model true
python replace.py "$BASE_MODEL" "$STAGE1_OUT"

echo "=========================================="
echo "Stage 2/2: full fine-tuning (1200 steps, eval every 50 steps)"
echo "=========================================="
NCCL_DEBUG=WARN DEEPSPEED_TIMEOUT=12000 deepspeed --num_gpus "$NUM_GPUS" --master_port="$MASTER_PORT" src/train.py \
    --deepspeed ds_config/ds_config_mmtsqa_new.json \
    --stage sft \
    --model_name_or_path "$STAGE1_OUT/checkpoint-23" \
    --dataset "align_256,ift" \
    --interleave_probs "0.9,0.1" \
    --do_train \
    --mix_strategy "interleave_over" \
    --template "mmtsr" \
    --finetuning_type full \
    --output_dir "$STAGE2_OUT" \
    --overwrite_output_dir \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 64 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --save_steps 50 \
    --learning_rate 1e-5 \
    --warmup_ratio 0.02 \
    --num_train_epochs 0 \
    --max_steps 1200 \
    --plot_loss \
    --fp16 \
    --save_only_model \
    --save_safetensors False \
    --trust_remote_code True \
    --cutoff_len 12000 \
    --preprocessing_num_workers 1 \
    --preprocessing_batch_size 1 \
    --dataloader_num_workers 32 \
    --ddp_find_unused_parameters false \
    --ddp_timeout 7200000 \
    --freeze_multi_modal_projector false \
    --freeze_vision_tower false
python replace.py "$BASE_MODEL" "$STAGE2_OUT"

echo "Training finished. Final checkpoints are under: $STAGE2_OUT"
