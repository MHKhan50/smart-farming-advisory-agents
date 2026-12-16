---
license: cc-by-4.0
tags: [image-classification, plant-disease, agriculture, selective-prediction, abstention, plantdoc]
pipeline_tag: image-classification
---
# PlantDoc Field Leaf-Disease Classifier with an "ask an agronomist" threshold

Three EfficientNet-B0 models (ImageNet-pretrained, fine-tuned on PlantDoc field photos, seeds 0-2) whose averaged
softmax names one of 28 crop-disease classes, plus confidence thresholds that decide when to answer and when to refer
the photo to an agronomist.

**Code, the leak audit and full results:** https://github.com/MHKhan50/smart-farming-advisory-agents

## Results on the 220 clean PlantDoc test photos (these weights)
16 official test photos are copies of training photos (11 with a different label) and were removed first.

| | Exact disease |
|---|---|
| Single seeds | 0.668, 0.673, 0.659 |
| 3 seeds averaged, every photo answered | **0.686** [0.627, 0.745] |

| Threshold set for (on held-out training photos) | Threshold | Photos answered | Accuracy on answered photos |
|---|---|---|---|
| 80% | 0.320 | 75.9% | 0.802 |
| 90% | 0.597 | 50.5% | **0.892** |

These weights were retrained on a Mac (MPS, full precision) with the same split, seeds and schedule as the Kaggle GPU
study, which scored 0.714 with the same method. The difference (six photos) is inside the interval. The study also
reports crop accuracy (0.87), healthy versus diseased (0.93), and that 2.3% of diseased leaves were called healthy.
Those numbers were not recomputed for these weights.

## Use
```python
import json, os, timm, torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
d = snapshot_download("MHkhan50/plantdoc-efficientnet-b0-selective-advice")
cfg = json.load(open(os.path.join(d, "config.json")))
models = []
for s in (0, 1, 2):
    m = timm.create_model("efficientnet_b0", num_classes=len(cfg["classes"]))
    m.load_state_dict(load_file(os.path.join(d, f"efficientnet_b0_seed{s}.safetensors"))); models.append(m.eval())
# x: a batch of photos, resize 288, centre crop 256, ImageNet normalisation
p = torch.stack([torch.softmax(m(x), 1) for m in models]).mean(0)
answer = p.max(1).values >= cfg["advice_thresholds"]["90%"]   # otherwise: refer to an agronomist
```

## Limits
One dataset and one split; several classes have fewer than five test photos; labels were not re-checked by an
agronomist. A research prototype, not an agronomy service.

## Licence and data
Weights: CC BY 4.0, trained on PlantDoc (Singh et al., 2020, CODS-COMAD; CC BY 4.0), which is not included here.
