#!/bin/bash
# Version 2 training on the Mac's GPU (Apple MPS), for when the Kaggle GPU quota is used up.
# Needs about 12 GB free disk (PlantDoc and the three datasets, including the augmented copies in their archives,
# which are downloaded but not used). Runs in the background; the Mac stays awake until it finishes.
set -e
cd "$(dirname "$0")/.."
FREE=$(df -g . | awk 'NR==2 {print $4}')
if [ "$FREE" -lt 12 ]; then echo "Only ${FREE} GB free; about 12 GB is needed. Free some space first."; exit 1; fi
PY=/usr/bin/python3
$PY -m pip install --user -q torch torchvision timm safetensors onnx scikit-learn scikit-image matplotlib pillow
nohup caffeinate -i $PY scripts/train_v2.py leaf_v2 15 > leaf_v2_train.log 2>&1 &
echo "Training started (process $!). Watch it with:  tail -f leaf_v2_train.log"
echo "Results will be in leaf_v2/results/summary_v2.json"
