#!/bin/bash
# Retrain 3 seeds on the Mac (MPS GPU; about 45-90 minutes), then upload to Hugging Face (needs `hf auth login`).
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q torch torchvision timm safetensors huggingface_hub scikit-learn scikit-image pillow
[ -d data/PlantDoc-Dataset ] || bash scripts/run.sh
PYTHONPATH=src python3 scripts/train_export.py hf_model
cp hf/README.md hf_model/README.md
python3 - <<'P'
from huggingface_hub import HfApi
api = HfApi(); repo = "MHkhan50/plantdoc-efficientnet-b0-selective-advice"
api.create_repo(repo, exist_ok=True)
api.upload_folder(folder_path="hf_model", repo_id=repo)
print("https://huggingface.co/" + repo)
P
