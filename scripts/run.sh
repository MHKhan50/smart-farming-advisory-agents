#!/bin/bash
# Downloads PlantDoc from the authors' GitHub repository (1.9 GB, not committed), cleans the split and runs the
# CPU baseline (about 4 minutes). The GPU model is in notebooks/kaggle_plantdoc_advisory_gpu.ipynb.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy scikit-learn scikit-image pillow pytest
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m farmadvice.run
