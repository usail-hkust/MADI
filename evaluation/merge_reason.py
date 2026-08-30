# Merge per-dataset evaluation results and recompute reasoning metrics.
# Aggregates detailed_result_gpt.json across datasets into exp/<path>/dataset_reason/.
import os
import json
import argparse
import numpy as np

def merge_and_evaluate_results(model_dict, dataset_list):
    """Merge detailed_result_gpt.json files from multiple datasets and recalculate metrics."""
    # Process each modality group
    for modality, models in model_dict.items():
        print(f"\n{'='*80}")
        print(f"Processing modality: {modality}")
        print(f"{'='*80}")

        # Process each model
        MULTPLE = False
        for model_name, model_info in models.items():
            print(f"\n[{model_name}] Starting merge...")

            base_path = model_info['path']
            if isinstance(base_path, list):
                MULTPLE = True
                base_path_list = base_path
                base_path = base_path_list[0]
                assert len(dataset_list) == len(base_path_list)
            else:
                base_path_list = None
            merged_detailed_result = []

            # Collect all detailed results from specified datasets
            current_idx = 0
            dataset_found = False

            for dataset_idx, dataset_name in enumerate(dataset_list):
                dataset_path = os.path.join(base_path if not MULTPLE else base_path_list[dataset_idx], dataset_name)
                if MULTPLE:
                    print("@@@@", model_name, dataset_path)
                result_file = os.path.join(dataset_path, "detailed_result_gpt.json")

                if not os.path.exists(result_file):
                    print(f"  Warning: {result_file} not found, skipping...")
                    continue

                dataset_found = True

                # Load detailed results
                with open(result_file, 'r', encoding='utf-8') as f:
                    detailed_data = json.load(f)

                # Reindex and append
                for item in detailed_data:
                    item['original_idx'] = item.get('idx', 0)
                    item['original_dataset'] = dataset_name
                    item['idx'] = current_idx
                    merged_detailed_result.append(item)
                    current_idx += 1

                print(f"  Loaded {len(detailed_data)} samples from {dataset_name}")

            if not dataset_found:
                print(f"  No datasets found for {model_name}, skipping...")
                continue

            print(f"  Total merged samples: {len(merged_detailed_result)}")

            # Recalculate statistics
            ability_result = {'categorical': {}, 'numerical': {}, 'reason': {}}
            overall_result = {'categorical': [], 'numerical': [], 'reason': []}
            num_stat_result = {'num_ts': {}, 'num_qs': {}}

            error_num = 0
            error_idx_list = []

            for result_idx, result in enumerate(merged_detailed_result):
                if result is None or 'evaluation' not in result:
                    error_num += 1
                    error_idx_list.append(result_idx)
                    continue

                evaluation_result = result['evaluation']

                # Parse results for each ability
                for ability, (cate_correct, num_correct, reason_correct, reason_detail, num_ts, num_qs) in evaluation_result.items():
                    # Initialize ability result lists
                    ability_result['categorical'].setdefault(ability, [])
                    ability_result['numerical'].setdefault(ability, [])
                    ability_result['reason'].setdefault(ability, [])

                    # Append results
                    ability_result['categorical'][ability].extend(cate_correct)
                    ability_result['numerical'][ability].extend(num_correct)
                    ability_result['reason'][ability].extend(reason_correct)

                    overall_result['categorical'].extend(cate_correct)
                    overall_result['numerical'].extend(num_correct)
                    overall_result['reason'].extend(reason_correct)

                    # Statistics by num_ts
                    num_stat_result["num_ts"].setdefault(num_ts, {
                        "overall": {'categorical': [], 'numerical': [], 'reason': []},
                        "ability": {'categorical': {}, 'numerical': {}, 'reason': {}}
                    })
                    num_stat_result["num_ts"][num_ts]["ability"]['categorical'].setdefault(ability, [])
                    num_stat_result["num_ts"][num_ts]["ability"]['numerical'].setdefault(ability, [])
                    num_stat_result["num_ts"][num_ts]["ability"]['reason'].setdefault(ability, [])
                    num_stat_result["num_ts"][num_ts]["ability"]['categorical'][ability].extend(cate_correct)
                    num_stat_result["num_ts"][num_ts]["ability"]['numerical'][ability].extend(num_correct)
                    num_stat_result["num_ts"][num_ts]["ability"]['reason'][ability].extend(reason_correct)
                    num_stat_result["num_ts"][num_ts]["overall"]['categorical'].extend(cate_correct)
                    num_stat_result["num_ts"][num_ts]["overall"]['numerical'].extend(num_correct)
                    num_stat_result["num_ts"][num_ts]["overall"]['reason'].extend(reason_correct)

                    # Statistics by num_qs
                    num_stat_result["num_qs"].setdefault(num_qs, {
                        "overall": {'categorical': [], 'numerical': [], 'reason': []},
                        "ability": {'categorical': {}, 'numerical': {}, 'reason': {}}
                    })
                    num_stat_result["num_qs"][num_qs]["ability"]['categorical'].setdefault(ability, [])
                    num_stat_result["num_qs"][num_qs]["ability"]['numerical'].setdefault(ability, [])
                    num_stat_result["num_qs"][num_qs]["ability"]['reason'].setdefault(ability, [])
                    num_stat_result["num_qs"][num_qs]["ability"]['categorical'][ability].extend(cate_correct)
                    num_stat_result["num_qs"][num_qs]["ability"]['numerical'][ability].extend(num_correct)
                    num_stat_result["num_qs"][num_qs]["ability"]['reason'][ability].extend(reason_correct)
                    num_stat_result["num_qs"][num_qs]["overall"]['categorical'].extend(cate_correct)
                    num_stat_result["num_qs"][num_qs]["overall"]['numerical'].extend(num_correct)
                    num_stat_result["num_qs"][num_qs]["overall"]['reason'].extend(reason_correct)

            # Calculate total tokens (if available)
            total_tokens = sum(item.get('num_tokens', 0) for item in merged_detailed_result)

            # Print results
            print(f"\n[RESULT] -----------------------------------------------------------------")
            print(f"[RESULT] Model: {model_name} ({modality})")
            print(f"[RESULT] Total: {len(merged_detailed_result)}, Success Evaluation: {len(merged_detailed_result) - error_num}")
            print(f"[RESULT] Detailed Categorical: {[(k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['categorical'].items()]}")
            print(f"[RESULT] Detailed Numerical: {[(k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['numerical'].items()]}")
            print(f"[RESULT] Detailed Reason: {[(k, round(float(np.mean(v)), 4)) for (k, v) in ability_result['reason'].items()]}")
            print(f"[RESULT] Overall Categorical: {round(float(np.mean(overall_result['categorical'])), 4)}; "
                  f"Overall Numerical: {round(float(np.mean(overall_result['numerical'])), 4)}; "
                  f"Overall Reason: {round(float(np.mean(overall_result['reason'])), 4)}")
            print(f"[RESULT] Consumed tokens: {total_tokens}")
            print(f"[RESULT] -----------------------------------------------------------------")

            # Save results
            model_output_dir = os.path.join(base_path, "dataset_reason")
            os.makedirs(model_output_dir, exist_ok=True)

            # Save merged detailed results
            with open(os.path.join(model_output_dir, "detailed_result_gpt_merged.json"), 'w', encoding='utf-8') as f:
                json.dump(merged_detailed_result, f, ensure_ascii=False, indent=4)

            # Save aggregated results
            result_summary = {
                'detail_categorical': {k: round(float(np.mean(v)), 4) for k, v in ability_result['categorical'].items()},
                'detail_numerical': {k: round(float(np.mean(v)), 4) for k, v in ability_result['numerical'].items()},
                'detail_reason': {k: round(float(np.mean(v)), 4) for k, v in ability_result['reason'].items()},
                'overall_categorical': round(float(np.mean(overall_result['categorical'])), 4),
                'overall_numerical': round(float(np.mean(overall_result['numerical'])), 4),
                'overall_reason': round(float(np.mean(overall_result['reason'])), 4),
                'consumed_tokens': total_tokens,
                'error_idx_list': error_idx_list,
                'error_num': error_num,
                'total_samples': len(merged_detailed_result),
                'datasets_merged': dataset_list
            }

            with open(os.path.join(model_output_dir, "result_gpt_merged.json"), 'w', encoding='utf-8') as f:
                json.dump(result_summary, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Merge reasoning evaluation results across datasets.')
    parser.add_argument('--model', type=str, default="M2TQ-vq-pall4-tunevis-twos2-try1-align-from23/checkpoint-950_0.01",
                        help='Model exp path relative to ./exp (default: the paper\'s main checkpoint)')
    parser.add_argument('--datasets', type=str, nargs='+', default=['dataset_a', 'dataset_b', 'dataset_mcq100'],
                        help='Dataset folders to merge (default: dataset_a dataset_b dataset_mcq100)')
    args = parser.parse_args()

    exp_root = os.environ.get("EXP_ROOT", "exp")
    model_dict = {
        "ours": {
            "MADI": {"type": "Train", "path": os.path.join(exp_root, args.model)},
        },
    }
    merge_and_evaluate_results(model_dict, args.datasets)
