"""Version 2 of the leaf model: PlantDoc's 13 crops plus wheat, cotton and rice, in one model.

Same recipe as version 1 (EfficientNet-B0, ImageNet-pretrained, 15 epochs, seeds 0-2, the same augmentation and
"ask an agronomist" thresholds), so the two versions can be compared on the same PlantDoc test photos.

Data
- PlantDoc: official split; test photos that copy a training photo are removed (as in version 1); 15% of the
  training photos hold out for the thresholds.
- Wheat, cotton, rice (pkcrops.py): original photos only, near-duplicates removed before splitting, then
  70/15/15 by class with a fixed seed.

Outputs in OUT (default leaf_v2/):
  hf_model/   three weight files and config.json (classes, thresholds, results), as in version 1
  demo/       one ONNX graph averaging the three seeds, meta.js, example photos (for the Space and the adviser)
  results/    summary_v2.json, data_manifest.csv, figures

Runs on a CUDA GPU (Kaggle), Apple MPS, or CPU.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from safetensors.torch import save_file
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "src")
from farmadvice import data as D, pkcrops as P          # noqa: E402
from farmadvice.run import evaluate                      # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "leaf_v2")
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 15
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
D.HEALTHY |= P.HEALTHY                                   # evaluate() reads the healthy classes from here
COLOURS = {"blue": "#1F5AA6", "yellow": "#F2B705", "green": "#7CC576", "red": "#D62828"}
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
    with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
        for xb, _ in DataLoader(DS(rows, plain, classes), 64, num_workers=4):
            out.append(torch.softmax(model(xb.to(dev)).float(), 1).cpu().numpy())
    return np.concatenate(out)


def load_data(root="data"):
    pd = D.items(root); dup = D.clean_split(pd, 4)
    for x in pd:
        x["source"] = "plantdoc"
    tr = [x for x in pd if x["split"] == "train"]
    y = [x["label"] for x in tr]
    i_fit, i_val = train_test_split(np.arange(len(tr)), test_size=0.15, random_state=0, stratify=y)
    rows = {"train": [tr[i] for i in i_fit], "val": [tr[i] for i in i_val],
            "test": [x for x in pd if x["split"] == "test"]}
    report = {"plantdoc": {"test_removed_as_duplicates": dup["removed"]}}
    for crop in ("wheat", "cotton", "rice"):
        root_c = P.download(crop, Path(root) / "pkcrops")
        items, unknown = P.photos(root_c, crop)
        kept, dropped = P.drop_near_duplicates(items)
        parts = P.split(kept, seed=0)
        for k in rows:
            rows[k] += [dict(x, source=crop) for x in parts[k]]
        counts = {}
        for x in kept:
            counts[x["label"]] = counts.get(x["label"], 0) + 1
        report[crop] = {"photos": len(items), "near_duplicates_removed": dropped, "per_class": counts,
                        "folders_without_a_class": unknown[:20], "dataset": P.DATASETS[crop]}
        print(f"{crop}: {len(items)} photos, {dropped} near-duplicates removed, classes {counts}", flush=True)
        if len(counts) < 2:
            raise SystemExit(f"{crop}: fewer than two classes found; check folders_without_a_class: {unknown[:10]}")
    return rows, report


def train(seed, rows, classes, out_dir):
    torch.manual_seed(seed); np.random.seed(seed)
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.05)
    dl = DataLoader(DS(rows["train"], aug, classes), 32, shuffle=True, num_workers=4, drop_last=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EPOCHS * len(dl))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    for ep in range(EPOCHS):
        model.train(); t = time.time()
        for xb, yb in dl:
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(xb.to(dev)), yb.to(dev), label_smoothing=0.1)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        print(f"seed {seed} epoch {ep + 1}/{EPOCHS}: loss {loss.item():.3f} ({time.time() - t:.0f}s)", flush=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(out_dir / f"efficientnet_b0_seed{seed}.safetensors"))
    return model, predict(model, rows["val"], classes), predict(model, rows["test"], classes)


def by_source(prob, rows, classes, thresholds):
    out = {}
    y = np.array([classes.index(x["label"]) for x in rows])
    for src in ("plantdoc", "wheat", "cotton", "rice"):
        m = np.array([x["source"] == src for x in rows])
        if not m.any():
            continue
        p, yy = prob[m], y[m]
        res = {"n_test": int(m.sum()), "accuracy": float((p.argmax(1) == yy).mean()), "policies": {}}
        for k, t in thresholds.items():
            ans = p.max(1) >= t
            res["policies"][k] = {"coverage": float(ans.mean()),
                                  "acc_answered": float((p.argmax(1)[ans] == yy[ans]).mean()) if ans.any() else None}
        out[src] = res
    return out


def figures(summary, prob, y, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    src = summary["by_source"]
    names = list(src)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [src[n]["accuracy"] for n in names], 0.4, color=COLOURS["blue"], label="Every photo answered")
    ax.bar(x + 0.2, [src[n]["policies"]["90%"]["acc_answered"] or 0 for n in names], 0.4, color=COLOURS["yellow"],
           label="Answered at the 90% threshold")
    for i, n in enumerate(names):
        ax.text(i + 0.2, (src[n]["policies"]["90%"]["acc_answered"] or 0) + 0.01,
                f"{src[n]['policies']['90%']['coverage']:.0%} answered", ha="center", fontsize=8)
    ax.set_xticks(x, [n.capitalize() if n != "plantdoc" else "PlantDoc (13 crops)" for n in names])
    ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy on test photos"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "accuracy_by_source.png", dpi=200); plt.close(fig)

    conf = prob.max(1); right = prob.argmax(1) == y
    order = np.argsort(-conf); cov = np.arange(1, len(y) + 1) / len(y); acc = np.cumsum(right[order]) / np.arange(1, len(y) + 1)
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(cov, acc, color=COLOURS["blue"], lw=2)
    for k, c in (("80%", "green"), ("90%", "red")):
        pol = summary["policies"][k]
        ax.scatter([pol["coverage"]], [pol["acc_answered"]], color=COLOURS[c], zorder=3, label=f"{k} threshold")
    ax.set_xlabel("Share of photos answered"); ax.set_ylabel("Accuracy on answered photos")
    ax.set_ylim(0.5, 1.01); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "coverage_accuracy_v2.png", dpi=200); plt.close(fig)


class Ensemble(torch.nn.Module):
    def __init__(self, models):
        super().__init__(); self.m = torch.nn.ModuleList([m.eval().float().cpu() for m in models])

    def forward(self, x):
        return torch.stack([torch.softmax(m(x), 1) for m in self.m]).mean(0)


def export_demo(models, classes, thresholds, policies, rows, out):
    out.mkdir(parents=True, exist_ok=True)
    net = Ensemble(models).eval()
    torch.onnx.export(net, torch.zeros(1, 3, 256, 256), str(out / "plantdoc_effb0_ensemble.onnx"),
                      input_names=["image"], output_names=["probs"], opset_version=17, dynamo=False)
    wanted = ["Wheat leaf blight", "Cotton leaf curl virus", "Rice brown spot", "Tomato Septoria leaf spot",
              "Corn rust leaf", "Apple leaf"]
    picks = []
    with torch.no_grad():
        for w in wanted:
            for x in [r for r in rows if r["label"] == w]:
                p = net(plain(Image.open(x["path"]).convert("RGB"))[None])[0].numpy()
                if classes[p.argmax()] == w and p.max() > 0.6:
                    picks.append(x); break
    for i, x in enumerate(picks, 1):
        im = Image.open(x["path"]).convert("RGB"); im.thumbnail((800, 800)); im.save(out / f"example_{i}.jpg", quality=90)
    with torch.no_grad():
        ref = [net(plain(Image.open(out / f"example_{i}.jpg").convert("RGB"))[None])[0].numpy().tolist()
               for i in range(1, len(picks) + 1)]
    meta = {"version": 2, "classes": classes, "healthy": sorted(c for c in classes if c in D.HEALTHY),
            "crops": [D.crop(c) for c in classes], "thresholds": thresholds, "policies": policies,
            "examples": [{"file": f"example_{i}.jpg", "label": x["label"]} for i, x in enumerate(picks, 1)],
            "reference_probs": ref}
    (out / "meta.js").write_text("export const META = " + json.dumps(meta, default=float) + ";\n")
    print("examples:", [x["label"] for x in picks], flush=True)


def main():
    rows, report = load_data()
    classes = sorted({x["label"] for k in rows for x in rows[k]})
    missing = [c for c in classes if c not in json.loads(Path("src/farmadvice/advice_cards.json").read_text())]
    if missing:
        raise SystemExit(f"no advice card for: {missing}")
    print({k: len(v) for k, v in rows.items()}, len(classes), "classes", "on", dev, flush=True)
    hf, res_dir = OUT / "hf_model", OUT / "results"
    hf.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "data_manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["split", "source", "label", "file"])
        for k in rows:
            for x in rows[k]:
                w.writerow([k, x["source"], x["label"], Path(x["path"]).name])
    models, vals, tests = [], [], []
    for seed in (0, 1, 2):
        m, v, t = train(seed, rows, classes, hf)
        models.append(m); vals.append(v); tests.append(t)
    yval = np.array([classes.index(x["label"]) for x in rows["val"]])
    yte = np.array([classes.index(x["label"]) for x in rows["test"]])
    val, prob = np.mean(vals, 0), np.mean(tests, 0)
    res = evaluate(val, yval, prob, yte, classes, "EfficientNet-B0 v2 (PlantDoc + wheat, cotton, rice), 3-seed mean")
    thresholds = {k: v["threshold"] for k, v in res["policies"].items()}
    summary = {"version": 2, "device": dev, "epochs": EPOCHS, "split": {k: len(v) for k, v in rows.items()},
               "data": report, "per_seed_test_accuracy": [float((p.argmax(1) == yte).mean()) for p in tests],
               "overall": res, "policies": res["policies"], "by_source": by_source(prob, rows["test"], classes, thresholds),
               "version_1_on_plantdoc_test": {"kaggle_gpu": 0.714, "published_weights": 0.686}}
    (res_dir / "summary_v2.json").write_text(json.dumps(summary, indent=1, default=float))
    np.savez_compressed(res_dir / "probs_v2.npz", prob=prob, y=yte, val=val, yval=yval, classes=classes,
                        source=np.array([x["source"] for x in rows["test"]]))
    figures(summary, prob, yte, res_dir)
    cfg = {"architecture": "timm efficientnet_b0", "version": 2, "classes": classes,
           "healthy_classes": sorted(c for c in classes if c in D.HEALTHY),
           "input": "RGB, resize 288, centre crop 256, ImageNet mean/std", "ensemble": "average the softmax of the 3 seeds",
           "advice_thresholds": thresholds, "per_seed_test_accuracy": summary["per_seed_test_accuracy"],
           "datasets": {"plantdoc": "Singh et al. 2020 (CC BY 4.0)", **{c: P.DATASETS[c] for c in ("wheat", "cotton", "rice")}},
           "results": res, "by_source": summary["by_source"]}
    (hf / "config.json").write_text(json.dumps(cfg, indent=1, default=float))
    export_demo(models, classes, thresholds, res["policies"], rows["test"], OUT / "demo")
    print(json.dumps({"overall_acc": res["acc_ci"], "policies": res["policies"],
                      "by_source": summary["by_source"]}, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
