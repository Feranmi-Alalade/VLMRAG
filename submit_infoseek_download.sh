#!/bin/bash

#SBATCH --job-name=infoseek_download
#SBATCH --partition=STUD
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/infoseek_download_%j.out
#SBATCH --error=logs/infoseek_download_%j.err

cd /home/alalade/VLMRAG || exit 1

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"

.venv/bin/python -u scripts/download_infoseek_images.py

status=$?

echo "End time: $(date)"
echo "Exit status: $status"

exit "$status"