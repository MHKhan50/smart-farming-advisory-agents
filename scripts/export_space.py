"""Build the browser demo: the three exported seeds averaged inside one ONNX graph, three example photos from the
clean test set, and reference probabilities that the browser must reproduce."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, "src")
from farmadvice import data as D  # noqa: E402

MODEL, OUT = Path("hf_model"), Path("demo")
cfg = json.loads((MODEL / "config.json").read_text()); classes = cfg["classes"]


class Ensemble(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = torch.nn.ModuleList()
        for s in (0, 1, 2):
            m = timm.create_model("efficientnet_b0", num_classes=len(classes))
            m.load_state_dict(load_file(str(MODEL / f"efficientnet_b0_seed{s}.safetensors"))); self.m.append(m.eval())

    def forward(self, x):
        return torch.stack([torch.softmax(m(x), 1) for m in self.m]).mean(0)


plain = T.Compose([T.Resize(288), T.CenterCrop(256), T.ToTensor(),
                   T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
net = Ensemble().eval()
torch.onnx.export(net, torch.zeros(1, 3, 256, 256), str(OUT / "plantdoc_effb0_ensemble.onnx"), input_names=["image"],
                  output_names=["probs"], opset_version=17, dynamo=False)

it = D.items("data"); dup = D.clean_split(it, 4)
te = [x for x in it if x["split"] == "test"]
removed = set(dup["paths"]); te = [x for x in te if x["path"] not in removed]
picks, ref = [], []
wanted = ["Tomato Septoria leaf spot", "Corn rust leaf", "Apple leaf"]       # one disease per crop, one healthy
with torch.no_grad():
    for w in wanted:
        for x in [r for r in te if r["label"] == w]:
            p = net(plain(Image.open(x["path"]).convert("RGB"))[None])[0].numpy()
            if classes[p.argmax()] == w and p.max() > 0.6:
                picks.append(x); ref.append(p); break
for i, x in enumerate(picks, 1):
    im = Image.open(x["path"]).convert("RGB"); im.thumbnail((800, 800)); im.save(OUT / f"example_{i}.jpg", quality=90)
# reference on the saved JPEGs (what the browser will read)
with torch.no_grad():
    ref = [net(plain(Image.open(OUT / f"example_{i}.jpg").convert("RGB"))[None])[0].numpy().tolist()
           for i in range(1, len(picks) + 1)]
meta = {"classes": classes, "healthy": cfg["healthy_classes"], "crops": [D.crop(c) for c in classes],
        "thresholds": cfg["advice_thresholds"], "policies": cfg["results"]["policies"],
        "examples": [{"file": f"example_{i}.jpg", "label": x["label"]} for i, x in enumerate(picks, 1)],
        "reference_probs": ref}
(OUT / "meta.js").write_text("export const META = " + json.dumps(meta, default=float) + ";\n")
print("examples:", [x["label"] for x in picks]); print("onnx MB:", round((OUT / "plantdoc_effb0_ensemble.onnx").stat().st_size / 1e6, 1))
