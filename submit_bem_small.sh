#!/bin/bash
#SBATCH --job-name=bem_b0_4b_full
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/bem_b0_4b_full_%j.log
#SBATCH --error=logs/bem_b0_4b_full_%j.err

set -euo pipefail

cd /home/alalade/mensink_reproduction

source .venv/bin/activate

mkdir -p logs
mkdir -p outputs/b0_small/bem
mkdir -p models/tfhub_cache

export TF_CPP_MIN_LOG_LEVEL=2
export TFHUB_CACHE_DIR=/home/alalade/mensink_reproduction/models/tfhub_cache
export TF_FORCE_GPU_ALLOW_GROWTH=true

echo "============================================================"
echo "GPU CHECK"
echo "============================================================"

nvidia-smi

echo
echo "TensorFlow GPU devices:"

python - <<'PY'
import tensorflow as tf

print("TensorFlow:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

print("GPUs:", gpus)

if not gpus:
    raise RuntimeError(
        "TensorFlow cannot see the allocated GPU."
    )
PY

echo
echo "============================================================"
echo "STARTING FULL BEM EVALUATION"
echo "============================================================"

python -u scripts/evaluate_b0_bem.py \
    --predictions outputs/b0_small/predictions.jsonl \
    --test-csv data/encyclopedic_vqa/b0_available_test.csv \
    --scores-output outputs/b0_small/bem/scores.jsonl \
    --summary-output outputs/b0_small/bem/summary.json \
    --csv-output outputs/b0_small/bem/results.csv