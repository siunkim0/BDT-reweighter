#!/usr/bin/env bash
# One-shot: train reweighter + validate. Assumes skimmed parquet exists.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
TAG="${TAG:-v1}"

mkdir -p logs data/models plots reports

$PY -m src.train_reweighter \
    --ntuples data/ntuples/ \
    --selection config/selection.yaml \
    --out data/models/gbreweighter_${TAG}.pkl \
    2>&1 | tee logs/train_${TAG}.log

$PY -m src.validate \
    --model data/models/gbreweighter_${TAG}.pkl \
    --ntuples data/ntuples/ \
    --selection config/selection.yaml \
    --plots plots/${TAG}/ \
    --report reports/validation_${TAG}.md \
    2>&1 | tee logs/validate_${TAG}.log
