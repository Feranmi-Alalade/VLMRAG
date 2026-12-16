#!/bin/bash
#SBATCH --job-name=inspect_kb
#SBATCH --partition=STUD
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/inspect_kb_%j.log
#SBATCH --error=logs/inspect_kb_%j.err

set -euo pipefail

cd /home/alalade/VLMRAG

source .venv/bin/activate

echo "============================================================"
echo "KNOWLEDGE BASE INSPECTION"
echo "============================================================"

.venv/bin/python -u scripts/retrieval/inspect_knowledge_bases.py \
    --dataset all

echo "============================================================"
echo "INSPECTION COMPLETE"
echo "============================================================"