#!/bin/bash
# Starts the v2 training on Kaggle's GPU from the terminal (needs the Kaggle CLI and ~/.kaggle/kaggle.json).
# Notebook name on Kaggle: leaf-advisor-v2-gpu. About 1.5-2.5 hours on a T4.
set -e
cd "$(dirname "$0")/.."
U=$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])")
D=$(mktemp -d)
cp notebooks/leaf-advisor-v2-gpu/leaf-advisor-v2-gpu.ipynb "$D/"
cat > "$D/kernel-metadata.json" <<J
{"id": "$U/leaf-advisor-v2-gpu", "title": "leaf-advisor-v2-gpu", "code_file": "leaf-advisor-v2-gpu.ipynb",
 "language": "python", "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
J
OUTPUT=$(kaggle kernels push -p "$D" 2>&1 | grep -v -i "warn")
echo "$OUTPUT"
if echo "$OUTPUT" | grep -qi "error"; then
  echo "Not started. On a Mac instead:  bash scripts/train_v2_mac.sh"
  exit 1
fi
echo "Progress: https://www.kaggle.com/code/$U/leaf-advisor-v2-gpu"
echo "When it finishes:  kaggle kernels output $U/leaf-advisor-v2-gpu -p ~/Downloads/leaf-v2"
