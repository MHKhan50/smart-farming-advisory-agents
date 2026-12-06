#!/bin/bash
# Export the ONNX ensemble and examples (needs hf_model/ from upload_hf_model.sh), then publish the static Space.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q onnx onnxruntime huggingface_hub
PYTHONPATH=src python3 scripts/export_space.py
python3 - <<'P'
import onnxruntime as ort, numpy as np, json, re
sess = ort.InferenceSession("demo/plantdoc_effb0_ensemble.onnx")
p = sess.run(None, {"image": np.zeros((1, 3, 256, 256), np.float32)})[0]
print("onnx check: sums to", round(float(p.sum()), 4))
P
cat > /tmp/space_readme.md <<'R'
---
title: Leaf Check
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: cc-by-4.0
short_description: Plant disease from a field photo, or "ask an agronomist"
---
R
python3 - <<'P'
from huggingface_hub import HfApi
api = HfApi(); repo = "MHkhan50/leaf-check"
api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_file(path_or_fileobj="/tmp/space_readme.md", path_in_repo="README.md", repo_id=repo, repo_type="space")
api.upload_folder(folder_path="demo", repo_id=repo, repo_type="space",
                  allow_patterns=["index.html", "app.js", "meta.js", "*.onnx", "example_*.jpg"])
print("https://huggingface.co/spaces/" + repo)
P
