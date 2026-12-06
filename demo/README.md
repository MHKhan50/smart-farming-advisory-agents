# Browser demo (Leaf Check)

Source of the Space [huggingface.co/spaces/MHkhan50/leaf-check](https://huggingface.co/spaces/MHkhan50/leaf-check).
The three exported EfficientNet-B0 seeds are averaged inside one ONNX graph and run in the browser with ONNX Runtime
Web, so photos are never uploaded. `app.js` reproduces the training preprocessing (Pillow-style bilinear resize of the
shorter side to 288, centre crop 256, ImageNet normalisation) and applies the 80% and 90% advice thresholds.

`scripts/export_space.py` writes the ONNX file, three example test photos and `meta.js` (classes, thresholds and
Python reference probabilities); they are uploaded to the Space, not stored here. Open the Space with `?check=1` to
compare the browser's output with the Python reference. On the three examples the largest difference was 0.52 percentage points.
