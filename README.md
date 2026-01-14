# LLM Audit (VeilProbe baseline + Step2 IDEA)

This repository contains:

- **Step 1 (VeilProbe baseline)**: black-box pretraining membership detection via perturbation + mapper + residual features.
- **Step 2 (IDEA)**: an alternative member-detection pipeline (rewrite + embedding + projection/classification).

The repo is tuned for running on UNSW CSE servers (e.g., `icml1`) without interfering with other users.

## Server layout (per DKR team rules)

- **Code** (small): in your home directory, e.g. `/home/z5609480/llm_audit_repo/`
- **Large files** (models, datasets, runs/results): **ONLY** under:
  - `/data1/yinsiz/data_contamination/`

All provided `configs/server/...` write models/datasets/runs to `/data1/yinsiz/data_contamination/`.

## Quickstart (server)

1) **Create directories**

```bash
mkdir -p /data1/yinsiz/data_contamination/{.cache/hf,datasets,runs,.cache/nltk}
```

2) **Create a conda environment**

```bash
conda create -n llm_audit python=3.11 -y
conda activate llm_audit
pip install -r requirements.txt
```

3) **Set environment variables (recommended)**

```bash
export HF_HOME=/data1/yinsiz/data_contamination/.cache/hf
export TRANSFORMERS_CACHE=/data1/yinsiz/data_contamination/.cache/hf
export HF_DATASETS_CACHE=/data1/yinsiz/data_contamination/.cache/hf/datasets
export NLTK_DATA=/data1/yinsiz/data_contamination/.cache/nltk
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
```

5) **Login to Hugging Face (required for Llama 2 weights)**

```bash
huggingface-cli login
```

6) **Pick a free GPU (recommended)**

```bash
nvidia-smi
```

Then either:

- set `run.cuda_visible_devices` in the YAML, or
- export it in your shell, e.g.:

```bash
export CUDA_VISIBLE_DEVICES=7
```

7) **Prepare dataset (1000/1000)**

```bash
python scripts/prepare_dataset.py --config configs/server/step1_veilprobe_llama2_7b_base_1k.yaml
```

8) **Run Step 1 (Llama2-7B-base)**

```bash
python run_step1_veilprobe.py --config configs/server/step1_veilprobe_llama2_7b_base_1k.yaml
```

8b) **Run Step 1 (Llama2-7B-chat in refusal/alignment mode)**

This config wraps each prompt in an instruction template that encourages refusal and prevents verbatim continuation.

```bash
python run_step1_veilprobe.py --config configs/server/step1_veilprobe_llama2_7b_chat_1k_refuse.yaml
```

9) **Run Step 2 (rewrite=6)**

```bash
python run_step2_idea.py --config configs/server/step2_idea_llama2_7b_base_1k_r6.yaml
```

Artifacts will be written under:

- `/data1/yinsiz/data_contamination/runs/<run_name>/generated/`
- `/data1/yinsiz/data_contamination/runs/<run_name>/outputs/`

## Notes

- Step 1 sampling and perturbation now **resume automatically** if JSONL outputs already exist.
- Use `--force` to recompute a stage.



## Troubleshooting

### Dataset only generates a small number of pairs (e.g., 56)

This usually means you previously ran with a small subset config (e.g., `dataset.hf.max_per_class` or `ground_truth.total`) and the preprocessed `members.jsonl/nonmembers.jsonl` were cached.

- Re-run with `--force` (recommended) to rebuild the dataset cache.
- Or delete the cached files under `dataset.storage_dir` (e.g., `members.jsonl`, `nonmembers.jsonl`, `dataset_meta.json`).

The pipeline now records a `dataset_meta.json` fingerprint and will automatically rebuild if the dataset config changes.

### Llama2-13B is very slow / GPU util is 0

If you see `Some parameters are on the meta device because they were offloaded to the cpu` and generation is extremely slow, the model is being heavily offloaded to CPU.

- Prefer using **2 GPUs**: `export CUDA_VISIBLE_DEVICES=6,7` and set `target_llm.hf.device_map: auto` with `target_llm.hf.max_memory` across `cuda:0` and `cuda:1`.
- Keep `perturbation.proxy_device: cuda:0` so key-perturb + MLM run on GPU.
