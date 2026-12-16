#!/bin/bash
#SBATCH --job-name=b0_8b_bf16
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/b0_8b_bf16_%j.log
#SBATCH --error=logs/b0_8b_bf16_%j.err

set -euo pipefail

cd /home/alalade/mensink_reproduction

source .venv/bin/activate

mkdir -p logs
mkdir -p outputs/b0_8b_bf16

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "============================================================"
echo "B0 — QWEN3-VL-8B NATIVE BF16"
echo "============================================================"

echo
echo "GPU:"
nvidia-smi

echo
echo "Model:"
echo "/home/alalade/mensink_reproduction/models/qwen3-vl-8b"

echo
echo "Dataset:"
echo "data/encyclopedic_vqa/b0_available_test.csv"

echo
echo "Expected questions: 5750"

echo
echo "============================================================"
echo "STARTING INFERENCE"
echo "============================================================"

python -u scripts/run_b0.py \
    --model-path models/qwen3-vl-8b \
    --test-csv data/encyclopedic_vqa/b0_available_test.csv \
    --inaturalist-dir data/encyclopedic_vqa/images/inaturalist \
    --landmarks-dir data/encyclopedic_vqa/images/landmarks \
    --output outputs/b0_8b_bf16/predictions.jsonl \
    --max-new-tokens 64

echo
echo "============================================================"
echo "INFERENCE COMPLETE"
echo "============================================================"

wc -l outputs/b0_8b_bf16/predictions.jsonl