# VeilProbe paper-baseline optimization (what changed)

This repository was modified to more closely match the **VeilProbe (IJCAI-25)** baseline settings and feature pipeline:
- Key-token perturbation uses **gamma=10 (Top-10%)** semantics.
- Mapping features are extracted from **both encoder and decoder hidden states** using the four extraction modes described in the paper (**Full / Full-LT / LL / LLT**).
- Perturbation calibration features are computed as **Zc = Z_map(s,s_out) − Z_map(r,r_out)** and critical dimensions are selected via **Welch t-test** on a small ground-truth split (~50 samples).
- Prototype-based classifier is trained **episodically** with optional **Information Bottleneck (IB)** regularization, and evaluation is performed on **non-ground-truth** samples only (no leakage).

## Modified / added files

### Entry points
- `run_step1_veilprobe.py`
  - Adds `src/` to `sys.path` so you can run directly from repo root.
  - Applies `run.cuda_visible_devices` before importing downstream torch/transformers.
- `run_step2_idea.py`
  - Same root-run safety behavior as above.

### Config utilities
- `src/llm_audit/utils/config.py`
  - Adds `dump_config()` for reproducible saving of resolved configs.

### Step 1 pipeline
- `src/llm_audit/steps/step1_veilprobe.py`
  - Adds server-safe thread limiting.
  - Adds **ground-truth split** creation (`runs/<run.name>/ground_truth.json`).
  - Uses multi-proxy perturbation + re-sampling of perturbed suffixes.
  - Builds paper-style features + trains episodic proto(+IB) classifier.

### Perturbation
- `src/llm_audit/veilprobe/perturbation/perturb.py`
  - Adds **multi-proxy averaging** for saliency.
  - Interprets `gamma=10` as **10%** (paper setting); keeps `gamma<=1` as fraction for backward compatibility.

### Mapping feature extraction
- `src/llm_audit/veilprobe/mapper/extract.py`
  - Adds `extract_mapping_features()` and `MappingFeatureConfig`.
  - Implements the paper’s four feature volumes:
    - `full`, `full-lt`, `ll`, `llt`.

### Feature building
- `src/llm_audit/veilprobe/features/build.py`
  - Replaces simplified encoder-only features with paper-style:
    - Z_map from mapper encoder+decoder hidden states
    - Zc = Zs − Zr
    - t-test based critical feature selection on ground truth
    - final Z = Zs ⊕ Zc_selected

### Classifier
- `src/llm_audit/veilprobe/classifier/train.py`
  - Replaces leakage-prone prototype building with episodic training on ground truth only.
  - Adds IB embedder option and evaluates on non-ground-truth samples only.

### New configs
- `configs/server/step1_veilprobe_llama2_7b_base_paper.yaml`
  - A paper-aligned baseline config (n_suffixes=3, max_new_tokens=512, gamma=10, representation=full, gt_total=50, etc.)

