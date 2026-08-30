# Training Data

The training datasets are publicly released with the ChatTS project and are **not**
included in this repository. Download them from Hugging Face:

- Dataset: [ChatTSRepo/ChatTS-Training-Dataset](https://huggingface.co/datasets/ChatTSRepo/ChatTS-Training-Dataset)

For MADI training you need the following splits (place the `train.jsonl` of each
split at the paths below, matching `data/dataset_info.json`):

| Split        | Target file            | Stage that uses it     |
|--------------|------------------------|------------------------|
| `align_256`  | `data/align_256.jsonl` | Stage 1 + Stage 2 (0.9)|
| `ift`        | `data/ift.jsonl`       | Stage 1 + Stage 2 (0.1)|

```bash
# e.g. with huggingface-cli
huggingface-cli download ChatTSRepo/ChatTS-Training-Dataset align_256/train.jsonl --local-dir data
mv data/align_256/train.jsonl data/align_256.jsonl
huggingface-cli download ChatTSRepo/ChatTS-Training-Dataset ift/train.jsonl --local-dir data
mv data/ift/train.jsonl data/ift.jsonl
```

## Optional: generate the datasets yourself

The data-construction pipeline of ChatTS (attribute-based generation +
Time-Series Evol-Instruct) is included under `chatts/`. To generate the
alignment and instruction-following datasets from scratch:

1. Set `local_llm_path` (an LLM usable by vLLM, e.g. `Qwen/Qwen2.5-14B-Instruct`)
   and the other settings in `config/datagen_config.yaml`.
2. Run:

```bash
bash scripts/generate_align_datasets.sh          # align_*.jsonl + labels
python3 -m chatts.sft.generate_ift_dataset       # ift_*.jsonl
```

See the upstream [ChatTS](https://github.com/NetManAIOps/ChatTS) repository for
further details.

For quick smoke tests, `data/sample.py` builds small random subsets
(`align_256_sub10`, `ift_sub10`, ...) from the full files.
