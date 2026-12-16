#!/bin/bash
#SBATCH --job-name=bem_b0_4b_bf16
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/bem_b0_4b_bf16_%j.log
#SBATCH --error=logs/bem_b0_4b_bf16_%j.err

set -euo pipefail

cd /home/alalade/mensink_reproduction

source .venv/bin/activate

mkdir -p logs
mkdir -p outputs/b0_4b_bf16/bem
mkdir -p models/tfhub_cache

export TF_CPP_MIN_LOG_LEVEL=2
export TFHUB_CACHE_DIR=/home/alalade/mensink_reproduction/models/tfhub_cache
export TF_FORCE_GPU_ALLOW_GROWTH=true

echo "============================================================"
echo "B0 — QWEN3-VL-4B BF16 BEM EVALUATION"
echo "============================================================"

echo
echo "GPU:"
nvidia-smi

echo
echo "Checking TensorFlow GPU..."

python - <<'PY'
import tensorflow as tf

print("TensorFlow:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)

if not gpus:
    raise RuntimeError("TensorFlow cannot see the allocated GPU.")
PY

echo
echo "============================================================"
echo "STARTING BEM EVALUATION"
echo "============================================================"

python -u scripts/evaluate_b0_bem.py \
    --predictions outputs/b0_4b_bf16/predictions.jsonl \
    --test-csv data/encyclopedic_vqa/b0_available_test.csv \
    --scores-output outputs/b0_4b_bf16/bem/scores.jsonl \
    --summary-output outputs/b0_4b_bf16/bem/summary.json \
    --csv-output outputs/b0_4b_bf16/bem/results.csv

echo
echo "============================================================"
echo "BEM EVALUATION COMPLETE"
echo "============================================================"

cat outputs/b0_4b_bf16/bem/summary.json