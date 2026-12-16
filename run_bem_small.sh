#!/bin/bash

set -euo pipefail

export TF_CPP_MIN_LOG_LEVEL=2
export TFHUB_CACHE_DIR=/home/alalade/mensink_reproduction/models/tfhub_cache

python -u scripts/evaluate_b0_bem.py \
    --predictions outputs/b0_small/predictions.jsonl \
    --test-csv data/encyclopedic_vqa/b0_available_test.csv \
    --scores-output outputs/b0_small/bem/scores.jsonl \
    --summary-output outputs/b0_small/bem/summary.json \
    --csv-output outputs/b0_small/bem/results.csv