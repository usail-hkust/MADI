# Copyright 2024 Tsinghua University and ByteDance.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://opensource.org/license/mit
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import openai
import base64
import matplotlib.pyplot as plt
from loguru import logger
import numpy as np
import json
import os
from tqdm import tqdm
import traceback
from typing import *
import io
import argparse

from evaluation.evaluate_qa import evaluate_batch_qa

parser = argparse.ArgumentParser(description='Inference script for ChatTS model')
parser.add_argument('--model', type=str, required=True, default="ChatTS-14B", help='Model name/path')
parser.add_argument('--dataset', type=str, required=True, default="dataset_a", help='Dataset name/path')
# args = parser.parse_args()
args, unknown_args = parser.parse_known_args()

MODEL = args.model
DATA = args.dataset

# CONFIG
EXP = f'{MODEL}/{DATA}'
DATASET = f'./evaluation/dataset/{DATA}.json'

if __name__ == '__main__':
    dataset = json.load(open(DATASET))

    # Load from existing generation
    generated_answer = [{} for _ in range(len(dataset))]
    for file in os.listdir(f"exp/{EXP}"):
        if 'generated_answer' in file and file.endswith('.json'):
            cur_answer = json.load(open(os.path.join(f"exp/{EXP}", file)))
            for ans in cur_answer:
                generated_answer[ans['idx']] = ans
    
    # Evaluation
    evaluate_batch_qa(dataset, generated_answer, EXP, num_workers=16)
