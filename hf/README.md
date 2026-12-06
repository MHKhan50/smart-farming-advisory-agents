---
license: cc-by-4.0
library_name: timm
tags: [image-classification, plant-disease, agriculture, selective-prediction, abstention, plantdoc]
pipeline_tag: image-classification
---
# PlantDoc Field Leaf-Disease Classifier with an "ask an agronomist" threshold

Three EfficientNet-B0 models (ImageNet-pretrained, fine-tuned on PlantDoc field photos, seeds 0-2) whose averaged
softmax names one of 28 crop-disease classes, plus confidence thresholds that decide when to answer and when to refer
the photo to an agronomist.

**Code, the leak audit and full results:** https://github.com/MHKhan50/smart-farming-advisory-agents

## Results on the 220 clean PlantDoc test photos
16 official test photos are copies of training photos (11 with a different label) and were removed first.

| | Exact disease | Crop | Healthy vs diseased | Diseased called healthy |
|---|---|---|---|---|
| Every photo answered | 0.71 | 0.87 | 0.93 | 2.3% |

| Threshold set for | Photos answered | Accuracy on answered photos |
|---|---|---|
| 80% | about 75% | about 0.84 |
| 90% | about 53% | about 0.90 |

These are the study's numbers; `config.json` has the exact values for these weights and the thresholds to use.

## Use
```python
import json, timm, torch
from safetensors.torch import load_file
cfg = json.load(open("config.json"))
models = []
for s in (0, 1, 2):
    m = timm.create_model("efficientnet_b0", num_classes=len(cfg["classes"]))
    m.load_state_dict(load_file(f"efficientnet_b0_seed{s}.safetensors")); models.append(m.eval())
# x: a batch of photos, resize 288, centre crop 256, ImageNet normalisation
p = torch.stack([torch.softmax(m(x), 1) for m in models]).mean(0)
answer = p.max(1).values >= cfg["advice_thresholds"]["90%"]   # otherwise: refer to an agronomist
```

## Limits
One dataset and one split; several classes have fewer than five test photos; labels were not re-checked by an
agronomist. A research prototype, not an agronomy service.

## Licence and data
Weights: CC BY 4.0, trained on PlantDoc (Singh et al., 2020, CODS-COMAD; CC BY 4.0), which is not included here.
