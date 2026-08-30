from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
import torch
import os
import deepspeed
from transformers.integrations import HfDeepSpeedConfig
import json
from loguru import logger
import numpy as np

import argparse

parser = argparse.ArgumentParser(description='Inference script for ChatTS model')
parser.add_argument('--model', type=str, required=True, default="ChatTS-14B", help='Model name/path')
parser.add_argument('--dataset', type=str, required=True, default="dataset_a", help='Dataset name/path')
parser.add_argument('--dtype', type=str, required=False, default="float16", help='')
parser.add_argument('--postfix', type=str, required=False, default="", help='')
parser.add_argument('--temp', type=float, required=False, default=0.2, help='')
# args = parser.parse_args()
args, unknown_args = parser.parse_known_args()

MODEL = args.model
DATA = args.dataset
DTYPE = args.dtype
POSTFIX = args.postfix
TEMP = args.temp

# MODEL = "ChatTS-14B"
# DATA = "dataset_a"

temp_str = f"_{TEMP}"
EXP = f"{MODEL}{temp_str if TEMP != 0.2 else ''}{POSTFIX}/{DATA}"
# Model root directory; defaults to ./Models (can be overridden with the MODEL_ROOT env var)
MODEL_PATH = os.path.join(os.environ.get("MODEL_ROOT", "Models"), MODEL)
DATASET = f'./evaluation/dataset/{DATA}.json'
WORKDIR = os.path.abspath('./')

# Don't change the below config
BATCH_SIZE = 1
ENCODING_METHOD = 'sp'

# Initialize
local_rank = int(os.getenv("LOCAL_RANK", "0"))
world_size = int(os.getenv("WORLD_SIZE", "1"))
torch.cuda.set_device(local_rank)
torch.distributed.init_process_group(backend='nccl')
deepspeed.init_distributed()

save_path = os.path.join(WORKDIR, f"exp/{EXP}/generated_answer_{world_size}_{local_rank}.json")

if not os.path.exists(save_path):
    ds_config = {
        "fp16": {"enabled": True if DTYPE == "float16" else False},
        "bf16": {"enabled": False if DTYPE == "float16" else True},
        "zero_optimization": {
            "stage": 0,
            "overlap_comm": True,
            "contiguous_gradients": True,
        },
        "steps_per_print": 2000,
        "train_batch_size": world_size,
        "train_micro_batch_size_per_gpu": 1,
        "wall_clock_breakdown": False
    }
    dscfg = HfDeepSpeedConfig(ds_config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, tokenizer=tokenizer)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(processor, "vocab_add_tokens") and processor.vocab_add_tokens:
        model.resize_token_embeddings(len(tokenizer))
    ds_engine = deepspeed.initialize(model=model, config=ds_config)[0]
    model_engine = ds_engine.module
    model_engine.eval()

    # exit(-1)

def answer_question_list(question_list, ts_list, batch_size=BATCH_SIZE):
    answer_dict = {}
    total_cnt = len([i for i in range(len(question_list)) if i % world_size == local_rank])
    
    local_indices = [i for i in range(len(question_list)) if i % world_size == local_rank]
    
    for batch_start in range(0, len(local_indices), batch_size):
        batch_end = min(batch_start + batch_size, len(local_indices))
        batch_indices = local_indices[batch_start:batch_end]
        
        batch_question_list = [question_list[i] for i in batch_indices]
        batch_ts_list = []
        for i in batch_indices:
            if ts_list[i] is None:
                continue
            for ts in ts_list[i]:
                batch_ts_list.append(np.array(ts))
        ts_num_tokens = []
        for i in batch_indices:
            if ts_list[i] is None:
                ts_num_tokens.append(0)
            else:
                if 'patch_size' in model.config.ts:
                    ts_num_tokens.append(sum([len(t) for t in ts_list[i]]) // model.config.ts['patch_size'])
                else:
                    ts_num_tokens.append(sum([len(t) for t in ts_list[i]]))

        print(f"[worker {local_rank}] {len(batch_ts_list)=}, {batch_ts_list[0].shape=}, {batch_question_list=}")
        # try:
        inputs = processor(text=batch_question_list, timeseries=batch_ts_list, padding=True, return_tensors="pt")
        # except:
        #     print(f"==============================\n### {[len(ts) for ts in batch_ts_list]}\n==============================")
        #     raise ValueError
        inputs = {k: v.to(device=local_rank) if v is not None else None for k, v in inputs.items()}
        
        print(f"[worker {local_rank}] {inputs['input_ids'].shape=}, {inputs['attention_mask'].shape=}")

        with torch.no_grad():
            outputs = model_engine.generate(
                **inputs,
                synced_gpus=False, 
                max_length=inputs['input_ids'].shape[-1] + 1024,
                temperature=TEMP
            )
        
        for i, idx in enumerate(batch_indices):
            output = outputs[i]
            input_len = inputs['attention_mask'][i].sum().item()
            generated_output = output[input_len:]
            text_out = tokenizer.decode(generated_output, skip_special_tokens=True)
            print(f"[worker {local_rank}] {idx=}, {text_out=}")
            answer_dict[idx] = {
                'response': text_out,
                'num_tokens': int(ts_num_tokens[i] + input_len)
            }

        print(f"[worker {local_rank}] {len(answer_dict)}/{total_cnt} finished.")
    
    return answer_dict


if __name__ == '__main__':
    
    if not os.path.exists(save_path):
        
        dataset = json.load(open(DATASET))

        generated_answer = []
        exp_dir = os.path.join(WORKDIR, f"exp/{EXP}")
        print(f"Experiment directory: {exp_dir}")
        os.makedirs(exp_dir, exist_ok=True)
    
        # Generation
        logger.info("Start Generation...")
        question_list = []
        ts_list = []
        for idx in range(len(dataset)):
            sample = dataset[idx]
            prompt = sample['question']
            prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|><|im_start|>user\n{prompt}<|im_end|><|im_start|>assistant\n"

            question_list.append(prompt)
            ts_list.append(sample['timeseries'])
        answer = answer_question_list(question_list, ts_list)
        for idx, ans in answer.items():
            generated_answer.append({
                'idx': idx,
                'question_text': question_list[idx],
                'response': ans['response'],
                'num_tokens': ans['num_tokens']
            })

        # Save label
        json.dump(generated_answer, open(os.path.join(WORKDIR, f"exp/{EXP}/generated_answer_{world_size}_{local_rank}.json"), "wt"), ensure_ascii=False, indent=4)
