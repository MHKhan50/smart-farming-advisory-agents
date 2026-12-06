"""Retrain the GPU study's model (EfficientNet-B0, ImageNet-pretrained, 15 epochs, seeds 0-2) on a Mac (MPS) or
CPU, check it against the reported test accuracy, and save the three weight files and the advice thresholds for
Hugging Face. Same split, augmentation and schedule as notebooks/kaggle_plantdoc_advisory_gpu.ipynb."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import timm
import torchvision.transforms as T
from PIL import Image
from safetensors.torch import save_file
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "src")
from farmadvice import data as D            # noqa: E402
from farmadvice.run import evaluate          # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "hf_model")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
aug = T.Compose([T.RandomResizedCrop(256, scale=(0.5, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                 T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
plain = T.Compose([T.Resize(288), T.CenterCrop(256), T.ToTensor(), norm])


class DS(Dataset):
    def __init__(s, rows, tf, classes): s.r, s.tf, s.c = rows, tf, classes
    def __len__(s): return len(s.r)
    def __getitem__(s, i):
        x = s.r[i]; return s.tf(Image.open(x["path"]).convert("RGB")), s.c.index(x["label"])


def predict(model, rows, classes):
    model.eval(); out = []
    with torch.no_grad():
        for xb, _ in DataLoader(DS(rows, plain, classes), 64, num_workers=2):
            out.append(torch.softmax(model(xb.to(dev)).float(), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    it = D.items("data"); dup = D.clean_split(it, 4)
    classes = sorted({x["label"] for x in it})
    tr = [x for x in it if x["split"] == "train"]; te = [x for x in it if x["split"] == "test"]
    ytr = np.array([classes.index(x["label"]) for x in tr]); yte = np.array([classes.index(x["label"]) for x in te])
    i_fit, i_val = train_test_split(np.arange(len(tr)), test_size=0.15, random_state=0, stratify=ytr)
    OUT.mkdir(parents=True, exist_ok=True); vals, tests = [], []
    for seed in (0, 1, 2):
        torch.manual_seed(seed); np.random.seed(seed)
        model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(classes)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.05)
        dl = DataLoader(DS([tr[i] for i in i_fit], aug, classes), 32, shuffle=True, num_workers=2, drop_last=True)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=15 * len(dl))
        for ep in range(15):
            model.train(); t = time.time()
            for xb, yb in dl:
                loss = torch.nn.functional.cross_entropy(model(xb.to(dev)), yb.to(dev), label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            print(f"seed {seed} epoch {ep + 1}: loss {loss.item():.3f} ({time.time() - t:.0f}s)", flush=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                  str(OUT / f"efficientnet_b0_seed{seed}.safetensors"))
        vals.append(predict(model, [tr[i] for i in i_val], classes)); tests.append(predict(model, te, classes))
        print(f"seed {seed}: test accuracy {(tests[-1].argmax(1) == yte).mean():.3f}", flush=True)
    res = evaluate(np.mean(vals, 0), ytr[i_val], np.mean(tests, 0), yte, classes, "EfficientNet-B0, 3-seed mean")
    cfg = {"architecture": "timm efficientnet_b0", "classes": classes, "healthy_classes": sorted(D.HEALTHY),
           "input": "RGB, resize 288, centre crop 256, ImageNet mean/std", "ensemble": "average the softmax of the 3 seeds",
           "advice_thresholds": {k: v["threshold"] for k, v in res["policies"].items()},
           "test_clean_photos": len(te), "test_photos_removed_as_duplicates": dup["removed"],
           "per_seed_test_accuracy": [float((p.argmax(1) == yte).mean()) for p in tests], "results": res}
    (OUT / "config.json").write_text(json.dumps(cfg, indent=1, default=float))
    print(json.dumps({"ensemble_acc": res["acc_ci"], "policies": res["policies"]}, default=float, indent=1))


if __name__ == "__main__":
    main()
