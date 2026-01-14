#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/server_bootstrap.sh /data1/yinsiz/data_contamination

BASE=${1:-/data1/yinsiz/data_contamination}

mkdir -p "$BASE"/{repo,runs,datasets,.cache/hf,.cache/hf/offload,.cache/nltk}

cat <<EOF

Created directories under: $BASE

Suggested environment variables (put in your ~/.bashrc if desired):
export HF_HOME=$BASE/.cache/hf
export TRANSFORMERS_CACHE=$BASE/.cache/hf
export HF_DATASETS_CACHE=$BASE/.cache/hf/datasets
export NLTK_DATA=$BASE/.cache/nltk
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

EOF
