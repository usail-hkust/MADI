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

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

import json
import os
import numpy as np
import re
from typing import *
from loguru import logger
from tqdm import tqdm
import traceback
from multiprocessing import Pool
from evaluation.ragas.score import calculate_ragas_score


def split_sentences(text):
    abbreviations = ['max.', 'eg.', 'Mrs.', 'Dr.', 'Mr.']
    
    for abbr in abbreviations:
        escaped_abbr = re.escape(abbr)
        text = re.sub(escaped_abbr, abbr.replace('.', '<DOT>'), text)

    pattern = r'[.!?。！？,;，；](?!\d)'
    sentences = re.split(pattern, text)
    
    sentences = [s.strip().replace('<DOT>', '.') for s in sentences if s.strip()]
    
    return sentences

def split_period_sentences(text):
    abbreviations = ['max.', 'eg.', 'Mrs.', 'Dr.', 'Mr.']
    
    for abbr in abbreviations:
        escaped_abbr = re.escape(abbr)
        text = re.sub(escaped_abbr, abbr.replace('.', '<DOT>'), text)

    pattern = r'[.。](?!\d)'
    sentences = re.split(pattern, text)
    
    sentences = [s.strip().replace('<DOT>', '.') for s in sentences if s.strip()]
    
    return sentences

def match_metric_name(metric: str, sentence: str) -> bool:
    pattern = r'[^\u4e00-\u9fa5a-zA-Z]'
    sentence = re.sub(pattern, '', sentence).lower()
    metric = re.sub(pattern, '', metric).lower()

    return metric in sentence

def evaluate_trend(answer: str, attribute: dict, cols: List[str]):
    cate_correct = False
    sentences = split_sentences(answer)

    if len(sentences) == 0:
        return [0.0], [0.0], [], []

    if 'steady' in attribute['type']:
        if 'steady' in sentences[0]:
            cate_correct = True
    elif 'decrease' in attribute['type']:
        if 'decreas' in sentences[0].lower():
            cate_correct = True
    elif 'increase' in attribute['type']:
        if 'increas' in sentences[0].lower():
            cate_correct = True

    num_correct = []

    # Check start point
    for sentence in sentences:
        float_numbers = list(map(float, re.findall(r'-?\d+\.?\d*', sentence)))
        if float_numbers is None or len(float_numbers) == 0:
            continue
        if 'start' in sentence:
            if abs(attribute['start']) < 0.5:
                if abs(float_numbers[0]) < 0.5:
                    num_correct.append(1.0)
                else:
                    num_correct.append(0.0)
            else:
                num_correct.append(max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - attribute['start']) / abs(attribute['start']))))
            break
    else:
        num_correct.append(0.0)

    # Check amplitude
    if attribute['type'] != 'keep steady':
        for sentence in sentences:
            float_numbers = list(map(float, re.findall(r'-?\d+\.?\d*', sentence)))
            if float_numbers is None or len(float_numbers) == 0:
                continue
            if 'change value' in sentence or 'from left to right' in sentence:
                if abs(attribute['amplitude']) < 0.5:
                    if abs(float_numbers[0]) < 0.5:
                        num_correct.append(1.0)
                    else:
                        num_correct.append(0.0)
                else:
                    num_correct.append(max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - attribute['amplitude']) / abs(attribute['amplitude']))))
                break
        else:
            num_correct.append(0.0)

    return [cate_correct], num_correct, [], []

def evaluate_season(answer: str, attribute: dict, cols: List[str]):
    cate_correct = False
    sentences = split_sentences(answer)

    if len(sentences) == 0:
        return [0.0], [0.0], [], []

    if 'no' in attribute['type']:
        if 'no periodic' in sentences[0].lower():
            cate_correct = True
    else:
        if 'no' not in sentences[0].lower() and 'periodic' in sentences[0].lower():
            cate_correct = True

    num_correct = []

    if attribute['type'] != 'no periodic fluctuation':
        # Check period
        for sentence in sentences:
            float_numbers = list(map(float, re.findall(r'-?\d+\.?\d*', sentence)))
            if float_numbers is None or len(float_numbers) == 0:
                continue
            if 'each period' in sentence:
                num_correct.append(max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - attribute['period']) / abs(attribute['period']))))
                break
        else:
            num_correct.append(0.0)

        # Check amplitude
        for sentence in sentences:
            float_numbers = list(map(float, re.findall(r'-?\d+\.?\d*', sentence)))
            if float_numbers is None or len(float_numbers) == 0:
                continue
            if 'amplitude' in sentence:
                num_correct.append(max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - attribute['amplitude']) / abs(attribute['amplitude']))))
                break
        else:
            num_correct.append(0.0)
    else:
        num_correct = []

    return [cate_correct], num_correct, [], []

def evaluate_noise(answer: str, attribute: dict, cols: List[str]):
    cate_correct = False
    sentences = split_sentences(answer)

    if len(sentences) == 0:
        return [0.0], [0.0], [], []

    if 'almost no' in attribute['type']:
        if 'no noise' in sentences[0].lower():
            cate_correct = True
    else:
        if 'noisy' in sentences[0].lower():
            cate_correct = True

    num_correct = []

    # Check period
    if 'noisy' in attribute['type']:
        for sentence in sentences:
            float_numbers = list(map(float, re.findall(r'-?\d+\.?\d*', sentence)))
            if float_numbers is None or len(float_numbers) == 0:
                continue
            if 'standard' in sentence.lower() or 'std' in sentence.lower():
                num_correct.append(max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - attribute['std']) / abs(attribute['std']))))
                break
        else:
            num_correct.append(0.0)

    return [cate_correct], num_correct, [], []

def evaluate_local(answer: str, attribute: dict, cols: List[str]):
    cate_correct = []
    num_correct = []

    # Split into facts
    for feat in attribute:
        matched_flag = False
        pos_numerical = 0.0
        amp_numerical = 0.0
        for fact in re.split(r'[;；]', answer):
            sentences = re.split(r'[，。,;；]', fact)
            if type(feat['type']) == str:
                feat['type'] = [feat['type']]
            if any(i in sentences[0].lower() for i in feat['type']):
                # Check period and amplitude
                for sentence in sentences:
                    float_numbers = list(map(float, re.findall(r'-?\d+\.?\d*', sentence)))
                    if float_numbers is None or len(float_numbers) == 0:
                        continue
                    if 'position' in sentence.lower() or 'around point' in sentence.lower():
                        if abs(float_numbers[0] - feat['position']) > 64:
                            continue
                        pos_numerical = max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - feat['position']) / abs(feat['position'])))
                        matched_flag = True
                    if matched_flag and 'amplitude' in sentence.lower():
                        amp_numerical = max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - feat['amplitude']) / abs(feat['amplitude'])))
                if matched_flag:
                    break
        cate_correct.append(matched_flag)
        num_correct.append(pos_numerical)
        num_correct.append(amp_numerical)

    return cate_correct, num_correct, [], []

def evaluate_local_inductive(answer: str, attribute: dict, cols: List[str]):
    cate_correct = []
    num_correct = []
    reason_correct = []
    reason_details = []

    # Split into facts
    for feat in attribute:
        matched_flag = False
        pos_numerical = 0.0
        amp_numerical = 0.0
        reason_score = 0.0
        cur_detail = {}
        for fact in re.split(r'[;；]', answer):
            sentences = re.split(r'[，。,;；]', fact)
            if type(feat['type']) == str:
                feat['type'] = [feat['type']]
            if any(i in sentences[0].lower() for i in feat['type']):
                # Check period and amplitude
                for sentence in sentences:
                    float_numbers = list(map(float, re.findall(r'-?\d+\.?\d*', sentence)))
                    if float_numbers is None or len(float_numbers) == 0:
                        continue
                    if 'position' in sentence.lower() or 'around point' in sentence.lower():
                        if abs(float_numbers[0] - feat['position']) > 64:
                            continue
                        pos_numerical = max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - feat['position']) / abs(feat['position'])))
                        matched_flag = True
                    if matched_flag and 'amplitude' in sentence.lower():
                        amp_numerical = max(0.0, min(1.0, 1.0 - abs(float_numbers[0] - feat['amplitude']) / abs(feat['amplitude'])))
                if matched_flag:
                    # Evaluate the inductive
                    reason_score, cur_detail = calculate_ragas_score(
                        question='Please analyze the physical meaning of this local fluctuation in one sentence.',
                        response=split_period_sentences(fact)[-1],
                        label=feat['explain']
                    )
                    cur_detail.update({
                        'label': feat['explain'],
                        'response': split_period_sentences(fact)[-1]
                    })
                    break
        cate_correct.append(matched_flag)
        num_correct.append(pos_numerical)
        num_correct.append(amp_numerical)
        reason_correct.append(reason_score)
        reason_details.append(cur_detail)

    return cate_correct, num_correct, reason_correct, reason_details

def evaluate_shape_correlation_inductive(answer: str, attribute: dict, cols: List[str]):
    cate_correct = False
    sentences = split_sentences(answer)

    if len(sentences) == 0:
        return [False], [], [0.0], [{}]

    if attribute['label']:
        if 'yes' in sentences[0].lower():
            cate_correct = True
    else:
        if 'no' in sentences[0].lower():
            cate_correct = True

    num_correct = []
    reason_correct, reason_detail = calculate_ragas_score(
                        question='Explain why they are correlated/no correlated considering their physical meaning in one sentence.',
                        response=sentences[-1],
                        label=attribute['explain']
                    )

    return [cate_correct], num_correct, [reason_correct], [reason_detail]

def evaluate_local_correlation_inductive(answer: str, attribute: dict, cols: List[str]):
    cate_correct = False
    sentences = split_period_sentences(answer)

    if len(sentences) == 0:
        return [False], [], [0.0], [{}]

    if attribute['label']:
        if 'yes' in sentences[0].lower():
            # Check correlation type
            label_cols = set(map(tuple, attribute['pair']))
            answer_cols = set()

            # Split into facts
            for fact in sentences[1].split(';'):
                items = fact.strip().split(',')
                if len(items) == 2:
                    for col in cols:
                        if match_metric_name(col, items[0].strip()):
                            answer_cols.add((col, items[1].strip()))

            if label_cols == answer_cols:
                cate_correct = True
    else:
        if 'no' in sentences[0].lower():
            cate_correct = True

    num_correct = []
    reason_correct, reason_detail = calculate_ragas_score(
                        question='Explain why they are correlated/no correlated considering their physical meaning in one sentence.',
                        response=sentences[-1],
                        label=attribute['explain']
                    )

    return [cate_correct], num_correct, [reason_correct], [reason_detail]

def evaluate_shape_cluster_inductive(answer: str, attribute: dict, cols: List[str]):
    cate_correct = 0.0
    num_correct = []

    label_cols = set(attribute['cols'])
    answer_cols = set()

    sentences = split_period_sentences(answer)

    if len(sentences) == 0:
        return [0.0], [], [0.0], [{}]

    # Split into facts
    for fact in split_period_sentences(answer)[0].split(','):
        fact = fact.strip()
        for col in cols:
            if match_metric_name(col, fact):
                answer_cols.add(col)

    # Calculate f1-score for label and answer
    tp = len(label_cols & answer_cols)
    fp = len(answer_cols - label_cols)
    fn = len(label_cols - answer_cols)
    if tp + fp + fn > 0:
        cate_correct = 2 * tp / (2 * tp + fp + fn)

    num_correct = []
    reason_correct, reason_detail = calculate_ragas_score(
                        question='Explain why they have similar overall trend considering their physical meaning in one sentence.',
                        response=split_period_sentences(answer)[-1],
                        label=attribute['explain']
                    )

    return [cate_correct], num_correct, [reason_correct], [reason_detail]

def evaluate_local_cluster_inductive(answer: str, attribute: dict, cols: List[str]):
    cate_correct = 0.0
    num_correct = []

    label_cols = set(zip(attribute['cols'], [i[1] for i in attribute['col_idx']]))
    answer_cols = set()

    sentences = split_period_sentences(answer)

    if len(sentences) == 0:
        return [0.0], [], [0.0], [{}]

    # Split into facts
    for fact in split_period_sentences(answer)[0].split(';'):
        items = fact.strip().split(',')
        if len(items) == 2:
            for col in cols:
                if match_metric_name(col, items[0].strip()):
                    answer_cols.add((col, items[1].strip()))

    # Calculate f1-score for label and answer
    tp = len(label_cols & answer_cols)
    fp = len(answer_cols - label_cols)
    fn = len(label_cols - answer_cols)
    if tp + fp + fn > 0:
        cate_correct = 2 * tp / (2 * tp + fp + fn)

    num_correct = []
    reason_correct, reason_detail = calculate_ragas_score(
                        question='Explain why they have similar local fluctuations considering their physical meaning in one sentence.',
                        response=split_period_sentences(answer)[-1],
                        label=attribute['explain']
                    )

    return [cate_correct], num_correct, [reason_correct], [reason_detail]

def evaluate_deductive(answer: str, attribute: str, cols: List[str]):
    labels = split_sentences(attribute)
    sentences = split_sentences(answer)

    cur_reason_correct = 1.0
    if labels[0].lower().strip() in ['yes', 'no']:
        if sentences[0].lower().strip() != labels[0].lower().strip():
            cur_reason_correct = 0.0
        ragas_detail = {"label": labels[0], "response": sentences[0]}
    else:
        ragas_correct, ragas_detail = calculate_ragas_score(
                            question='According to the previous information, please answer Yes or No and explain it in detail.',
                            response=answer,
                            label=attribute
                        )
        cur_reason_correct = ragas_correct
    return [], [], [cur_reason_correct], [ragas_detail]

def evaluate_causal(answer: str, attribute: str, cols: List[str]):
    label = split_sentences(attribute)[0].lower().strip()
    answer_choice = split_sentences(answer)[0].lower().strip()
    if match_metric_name(label, answer_choice):
        reason_correct = 1.0
    else:
        reason_correct = 0.0
    return [], [], [reason_correct], [{'label': label, 'response': answer_choice}]

def evaluate_MCQ2(answer: str, attribute: str, cols: List[str]):
    if match_metric_name(attribute, answer):
        reason_correct = 1.0
    else:
        reason_correct = 0.0
    return [], [], [reason_correct], [{'label': attribute, 'response': answer}]

def ability_type_to_func(ability_type: str):
    return eval("evaluate_" + ability_type.replace('-', '_'))

def evaluate_qa(answer: str, sample: dict):
    answer_list = re.findall(r'(?:^|\n).*?\d+\.\s*(.*?)(?=\n.*?\d+\.|$)', answer, re.MULTILINE | re.DOTALL)
    num_questions = len(sample['attributes'])
    ability_types = sample['ability_types']
    matched_cnt = min(len(answer_list), num_questions)

    # Try match
    if matched_cnt < num_questions and matched_cnt == 1:
        idx_pos = []
        for idx in range(1, num_questions + 1):
            sub_str = f"{idx}. "
            if sub_str in answer:
                idx_pos.append(answer.index(sub_str))
            else:
                break

        if len(idx_pos) == num_questions:
            # Matched
            idx_pos.append(len(answer))
            answer_list = [answer[idx_pos[i] + len(f"{i+1}. "):idx_pos[i + 1]] for i in range(num_questions)]
            matched_cnt = min(len(answer_list), num_questions)
            print("[TRY MATCH 1]---------------------------")
            print(f"[TRY MATCH] {answer_list}")
            print("[TRY MATCH]---------------------------")
    elif num_questions == 1 and matched_cnt == 1 and len(answer_list[0].strip()) == 0:
        # Empty answer
        answer_list[0] = answer.rstrip()
        print("[TRY MATCH 2]---------------------------")
        print(f"[TRY MATCH] {answer_list}")
        print("[TRY MATCH]---------------------------")
    
    if matched_cnt < num_questions and answer.count(';') == num_questions - 1:
        answer_list = [part.strip() for part in answer.split(';')]
        matched_cnt = num_questions
        print("[TRY MATCH 3]---------------------------")
        print(f"[TRY MATCH] {answer_list}")
        print("[TRY MATCH]---------------------------")
    
    # print("===")
    # print(sample["question"])
    # print(answer)
    # print(answer_list)
    # print(num_questions, matched_cnt)
    # print("===")
    
    result = {}
    answer_list = answer_list[:matched_cnt]
    if num_questions < matched_cnt:
        answer_list = answer_list[:num_questions]
    elif num_questions > matched_cnt:
        answer_list = answer_list + ["None"] * (num_questions - matched_cnt)
    matched_cnt = len(answer_list)
    try:
        assert num_questions == matched_cnt
    except:
        print("~~~~~~~~~~~~~", num_questions, matched_cnt)
        print(sample["question"])
        print(answer)
        print(answer_list)
        print("~~~~~~~~~~~~~")
        raise ValueError
    len_ans = len(ability_types) if num_questions == matched_cnt else matched_cnt
    num_ts = len(sample["timeseries"])
    for i in range(len_ans):
        ability = ability_types[i]
        evaluate_func = ability_type_to_func(ability)
        cur_answer = answer_list[i] if i < matched_cnt else ""
        try:
            cate_correct, num_correct, reason_correct, reason_detail = evaluate_func(cur_answer, sample['attributes'][i], sample['cols'])
        except:
            print("~~~~~~~~~~~~~", num_questions, matched_cnt)
            print(sample["question"])
            print(answer)
            print(answer_list)
            print("~~~~~~~~~~~~~")
            raise ValueError
            
        if ability in result:
            # Extent current result to existed
            cate_correct = result[ability][0] + cate_correct
            num_correct = result[ability][1] + num_correct
            reason_correct = result[ability][2] + reason_correct
            reason_detail = result[ability][3] + reason_detail
        result[ability] = (cate_correct, num_correct, reason_correct, reason_detail, num_ts, num_questions)

    return result

def process_sample(args):
    idx, sample, generated_answer = args
    # try:
    label = sample['answer']

    # find idx in generated answer
    pos = None
    for i, item in enumerate(generated_answer):
        if item['idx'] == idx:
            pos = i
            break
    answer = generated_answer[pos]['response']
    evaluation_result = evaluate_qa(answer, sample)

    return {
        'idx': idx,
        'label': label,
        'response': answer,
        'evaluation': evaluation_result
    }
    # except Exception as err:
    #     logger.error(err)
    #     traceback.print_exc()
    #     return None

def evaluate_batch_qa(dataset, generated_answer, EXP, num_workers=8):
    detailed_result = []
    ability_result = {'categorical': {}, 'numerical': {}, 'reason': {}}
    overall_result = {'categorical': [], 'numerical': [], 'reason': []}
    num_stat_result = {'num_ts': {}, 'num_qs': {}}
    
    ADD_GPT = True
    if ADD_GPT:
        GPT_POSTFIX = "_gpt"
    else:
        GPT_POSTFIX = ""
    
    MUST = False if ADD_GPT else True
    if os.path.exists(f"exp/{EXP}/detailed_result{GPT_POSTFIX}.json") and not MUST:
        return

    # Evaluation
    logger.info("Start evaluation...")
    with Pool(processes=num_workers) as pool:
        results = list(tqdm(pool.imap(process_sample, [(idx, dataset[idx], generated_answer) for idx in range(len(dataset))]), total=len(dataset)))
    # results = [process_sample((idx, dataset[idx], generated_answer)) for idx in tqdm(range(len(dataset)))]
    drop_inds = None
    # drop_inds = [109, 118, 137, 142, 147, 148]

    error_num = 0
    error_idx_list = []
    for result_idx, result in enumerate(results):
        if result is None:
            error_num += 1
            error_idx_list.append(result_idx)
            continue
        if drop_inds is not None:
            if result_idx in drop_inds:
                error_num += 1
                error_idx_list.append(result_idx)
                continue

        detailed_result.append(result)
        evaluation_result = result['evaluation']

        # Parse naive result
        for ability, (cate_correct, num_correct, reason_correct, reason_detail, num_ts, num_qs) in evaluation_result.items():
            ability_result['categorical'].setdefault(ability, [])
            ability_result['numerical'].setdefault(ability, [])
            ability_result['reason'].setdefault(ability, [])

            ability_result['categorical'][ability].extend(cate_correct)
            ability_result['numerical'][ability].extend(num_correct)
            ability_result['reason'][ability].extend(reason_correct)

            overall_result['categorical'].extend(cate_correct)
            overall_result['numerical'].extend(num_correct)
            overall_result['reason'].extend(reason_correct)
            
            # ======
            num_stat_result["num_ts"].setdefault(num_ts, {"overall": {'categorical': [], 'numerical': [], 'reason': []}, 
                                                          "ability": {'categorical': {}, 'numerical': {}, 'reason': {}}})
            num_stat_result["num_ts"][num_ts]["ability"]['categorical'].setdefault(ability, [])
            num_stat_result["num_ts"][num_ts]["ability"]['numerical'].setdefault(ability, [])
            num_stat_result["num_ts"][num_ts]["ability"]['reason'].setdefault(ability, [])
            num_stat_result["num_ts"][num_ts]["ability"]['categorical'][ability].extend(cate_correct)
            num_stat_result["num_ts"][num_ts]["ability"]['numerical'][ability].extend(num_correct)
            num_stat_result["num_ts"][num_ts]["ability"]['reason'][ability].extend(reason_correct)
            num_stat_result["num_ts"][num_ts]["overall"]['categorical'].extend(cate_correct)
            num_stat_result["num_ts"][num_ts]["overall"]['numerical'].extend(num_correct)
            num_stat_result["num_ts"][num_ts]["overall"]['reason'].extend(reason_correct)
            
            num_stat_result["num_qs"].setdefault(num_qs, {"overall": {'categorical': [], 'numerical': [], 'reason': []}, 
                                                          "ability": {'categorical': {}, 'numerical': {}, 'reason': {}}})
            num_stat_result["num_qs"][num_qs]["ability"]['categorical'].setdefault(ability, [])
            num_stat_result["num_qs"][num_qs]["ability"]['numerical'].setdefault(ability, [])
            num_stat_result["num_qs"][num_qs]["ability"]['reason'].setdefault(ability, [])
            num_stat_result["num_qs"][num_qs]["ability"]['categorical'][ability].extend(cate_correct)
            num_stat_result["num_qs"][num_qs]["ability"]['numerical'][ability].extend(num_correct)
            num_stat_result["num_qs"][num_qs]["ability"]['reason'][ability].extend(reason_correct)
            num_stat_result["num_qs"][num_qs]["overall"]['categorical'].extend(cate_correct)
            num_stat_result["num_qs"][num_qs]["overall"]['numerical'].extend(num_correct)
            num_stat_result["num_qs"][num_qs]["overall"]['reason'].extend(reason_correct)

    # Calculate tokens
    total_tokens = 0
    for item in generated_answer:
        total_tokens += item.get('num_tokens', 0)

    logger.info(f"[RESULT] -----------------------------------------------------------------")
    logger.info(f"[RESULT] Experiment: {EXP}")
    logger.info(f"[RESULT] Total: {len(dataset)}, Success Evaluation: {len(detailed_result)}")
    logger.info(f"[RESULT] Detailed Categorical: {[(k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['categorical'].items()]}")
    logger.info(f"[RESULT] Detailed Numerical: {[(k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['numerical'].items()]}")
    logger.info(f"[RESULT] Detailed Reason: {[(k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['reason'].items()]}")
    logger.info(f"[RESULT] Overall Categorical: {round(float(np.mean(overall_result['categorical'])), 4)}; Overall Numerical: {round(float(np.mean(overall_result['numerical'])), 4)}; Overall Reason: {round(float(np.mean(overall_result['reason'])), 4)}")
    logger.info(f"[RESULT] Consumed tokens: {total_tokens}")
    logger.info(f"[RESULT] -----------------------------------------------------------------")

    # Save Result
    json.dump(detailed_result, open(f"exp/{EXP}/detailed_result{GPT_POSTFIX}{'_drop' if drop_inds is not None else ''}.json", "wt"), ensure_ascii=False, indent=4)
    json.dump({
        'detail_categorical': dict((k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['categorical'].items()),
        'detail_numerical': dict((k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['numerical'].items()),
        'detail_reason': dict((k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['reason'].items()),
        'overall_categorical': round(float(np.mean(overall_result['categorical'])), 4),
        'overall_numerical': round(float(np.mean(overall_result['numerical'])), 4),
        'overall_reason': round(float(np.mean(overall_result['reason'])), 4),
        'consumed_tokens': total_tokens, 
        'error_idx_list': error_idx_list, 
        'error_num': error_num, 
    }, open(f"exp/{EXP}/result{GPT_POSTFIX}{'_drop' if drop_inds is not None else ''}.json", "wt"), ensure_ascii=False, indent=4)
    json.dump({
        'detail_categorical': dict((k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['categorical'].items()),
        'detail_numerical': dict((k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['numerical'].items()),
        'detail_reason': dict((k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['reason'].items()),
        'overall_categorical': round(float(np.mean(overall_result['categorical'])), 4),
        'overall_numerical': round(float(np.mean(overall_result['numerical'])), 4),
        'overall_reason': round(float(np.mean(overall_result['reason'])), 4),
        'consumed_tokens': total_tokens, 
        'num_stats': {
            'num_ts': dict((kk, {
                'detail_categorical': dict((k, f"{round(float(np.mean(v)), 4)} / {len(v)}") for (k, v) in vv['ability']['categorical'].items()),
                'detail_numerical': dict((k, f"{round(float(np.mean(v)), 4)} / {len(v)}") for (k, v) in vv['ability']['numerical'].items()),
                'detail_reason': dict((k, f"{round(float(np.mean(v)), 4)} / {len(v)}") for (k, v) in vv['ability']['reason'].items()),
                'overall_categorical': f"{round(float(np.mean(vv['overall']['categorical'])), 4)} / {len(vv['overall']['categorical'])}",
                'overall_numerical': f"{round(float(np.mean(vv['overall']['numerical'])), 4)} / {len(vv['overall']['numerical'])}",
                'overall_reason': f"{round(float(np.mean(vv['overall']['reason'])), 4)} / {len(vv['overall']['reason'])}",
            }) for (kk, vv) in num_stat_result["num_ts"].items()), 
            'num_qs': dict((kk, {
                'detail_categorical': dict((k, f"{round(float(np.mean(v)), 4)} / {len(v)}") for (k, v) in vv['ability']['categorical'].items()),
                'detail_numerical': dict((k, f"{round(float(np.mean(v)), 4)} / {len(v)}") for (k, v) in vv['ability']['numerical'].items()),
                'detail_reason': dict((k, f"{round(float(np.mean(v)), 4)} / {len(v)}") for (k, v) in vv['ability']['reason'].items()),
                'overall_categorical': f"{round(float(np.mean(vv['overall']['categorical'])), 4)} / {len(vv['overall']['categorical'])}",
                'overall_numerical': f"{round(float(np.mean(vv['overall']['numerical'])), 4)} / {len(vv['overall']['numerical'])}",
                'overall_reason': f"{round(float(np.mean(vv['overall']['reason'])), 4)} / {len(vv['overall']['reason'])}",
            }) for (kk, vv) in num_stat_result["num_qs"].items()), 
        }
    }, open(f"exp/{EXP}/result_wnum{GPT_POSTFIX}{'_drop' if drop_inds is not None else ''}.json", "wt"), ensure_ascii=False, indent=4)
