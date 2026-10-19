#!/usr/bin/env bash
# End-to-end GeoRasterClassify run: archive -> query -> prep -> train -> evaluate -> predict.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python"
fi

echo "== 1/6 deterministic synthetic archive =="
"$PYTHON" scripts/make_synthetic_archive.py --out data/archive --n-scenes 6 --size 512

echo "== 2/6 archive query (STAC with local fallback) =="
"$PYTHON" -m georasterclassify.cli query --config configs/default.yaml

echo "== 3/6 preprocessing and scene-disjoint tiling =="
"$PYTHON" -m georasterclassify.cli prep --config configs/default.yaml

echo "== 4/6 train Random Forest + CNN =="
"$PYTHON" -m georasterclassify.cli train --config configs/default.yaml --model both

echo "== 5/6 evaluation, confusion matrices, and figures =="
"$PYTHON" -m georasterclassify.cli evaluate --config configs/default.yaml

echo "== 6/6 prediction, georeferencing check, and GeoJSON =="
"$PYTHON" -m georasterclassify.cli predict --config configs/default.yaml --model best

echo "Pipeline complete. Artifacts are in outputs/."
