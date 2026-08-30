import argparse
import os
import json
import numpy as np
from loguru import logger
from transformers import AutoTokenizer, AutoProcessor, AutoConfig

# ==========================================
# 1. Custom Token Counting Strategy Template
# ==========================================
def calculate_strategy(model_name, text_tokens_len, ts_patch_tokens_len, num_ts):

    model_name_lower = model_name.lower()

    # --- MODE 1: Only Text (Ignore Time Series) ---
    if any([tmp in model_name_lower for tmp in ["gem", "m2tq", "chattime"]]):
        return text_tokens_len

    # --- MODE 2: Standard (Text + TS Patches) ---
    elif any([tmp in model_name_lower for tmp in ["chatts", "itformer", "instructtime"]]):
        # Standard logic: Text + Time Series Patches
        return text_tokens_len + ts_patch_tokens_len

    else:
        raise ValueError

# ==========================================
# 2. Setup and Arguments
# ==========================================
parser = argparse.ArgumentParser(description='Token Counting Script')
parser.add_argument('--model', type=str, required=True, help='Model name')
parser.add_argument('--dataset', type=str, required=True, help='Dataset name')
parser.add_argument('--postfix', type=str, required=False, default="", help='')
# Removed dtype/temp as they are irrelevant for counting tokens
args, unknown_args = parser.parse_known_args()

MODEL = args.model
DATA = args.dataset
POSTFIX = args.postfix

EXP = f"{MODEL}{POSTFIX}/{DATA}"
# Model root directory; defaults to ./Models (can be overridden with the MODEL_ROOT env var)
MODEL_PATH = os.path.join(os.environ.get("MODEL_ROOT", "Models"), MODEL)
DATASET_PATH = f'./evaluation/dataset/{DATA}.json'
WORKDIR = os.path.abspath('./')

# Output path for the average statistics
save_path = os.path.join(WORKDIR, f"exp/{EXP}/token_statistics.json")

def main():
    if os.path.exists(save_path):
        logger.info(f"Statistics file already exists at {save_path}. Exiting.")
        return

    logger.info(f"Loading Configuration and Tokenizer from {MODEL_PATH}...")
    
    # [OPTIMIZATION]: Only load Config and Tokenizer. Do NOT load Model Weights.
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, tokenizer=tokenizer)

    # Determine Patch Size from Config
    # Adjust this key access based on your specific config structure
    patch_size = 8 # Default
    if hasattr(config, 'ts') and isinstance(config.ts, dict) and 'patch_size' in config.ts:
        patch_size = config.ts['patch_size']
    elif hasattr(config, 'patch_size'):
        patch_size = config.patch_size
    
    logger.info(f"Detected Patch Size: {patch_size}")

    # Load Dataset
    logger.info(f"Loading Dataset from {DATASET_PATH}...")
    dataset = json.load(open(DATASET_PATH))
    
    total_tokens_accumulated = 0
    valid_samples_count = 0
    
    logger.info("Starting Token Counting...")

    # Iterate through dataset
    for idx, sample in enumerate(dataset):
        # 1. Prepare Text
        prompt_text = sample['question']
        prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|><|im_start|>user\n{prompt_text}<|im_end|><|im_start|>assistant\n"
        
        # 2. Prepare Time Series
        raw_ts = sample['timeseries']
        ts_list = []
        raw_ts_points = 0
        num_ts = 0
        
        if raw_ts is not None:
            for ts in raw_ts:
                num_ts += 1
                arr = np.array(ts)
                ts_list.append(arr)
                raw_ts_points += len(arr)

        # 3. Process Inputs (Tokenize)
        # We process one by one to avoid complex padding logic for simple counting
        inputs = processor(
            text=[prompt], 
            timeseries=ts_list, 
            padding=False, # No padding needed for single sample calculation
            return_tensors="pt"
        )
        
        # 4. Calculate Raw Components
        # A. Text Tokens (Attention Mask Sum)
        text_tokens_len = inputs['attention_mask'].sum().item()
        
        # B. TS Patch Tokens
        # Logic: Total raw points divided by patch size
        if raw_ts is None or len(ts_list) == 0:
            ts_patch_tokens_len = 0
        else:
            ts_patch_tokens_len = raw_ts_points // patch_size

        # 5. Apply Strategy
        sample_total_tokens = calculate_strategy(MODEL, text_tokens_len, ts_patch_tokens_len, num_ts)
        
        total_tokens_accumulated += sample_total_tokens
        valid_samples_count += 1
        
        if idx % 20 == 0:
            print(f"Processed {idx}/{len(dataset)} | Current Avg: {total_tokens_accumulated/valid_samples_count:.2f}")

    # ==========================================
    # 3. Save Results
    # ==========================================
    if valid_samples_count > 0:
        avg_tokens = total_tokens_accumulated / valid_samples_count
    else:
        avg_tokens = 0

    result_data = {
        "model_name": MODEL,
        "dataset": DATA,
        "sample_count": valid_samples_count,
        "average_tokens": avg_tokens,
        "patch_size_used": patch_size,
        "calculation_strategy": "See code logic"
    }

    output_dir = os.path.dirname(save_path)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(save_path, "wt") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)
    
    logger.info(f"Finished! Average Tokens: {avg_tokens}")
    logger.info(f"Saved statistics to: {save_path}")

if __name__ == '__main__':
    main()