"""Clean the split, train the CPU baseline, evaluate the advice layer. Also re-scores probabilities from the GPU
notebook (--probs) with the same code."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data as D
from .advice import selective, threshold_for


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def evaluate(oof, ytr, prob, yte, classes, name):
    res = {"model": name, "n_test": int(len(yte)),
           "acc_ci": boot_ci(prob.argmax(1) == yte),
           "selective": selective(prob, yte, classes, D.HEALTHY, D.crop), "policies": {}}
    for target in (0.7, 0.8, 0.9):
        t = threshold_for(oof.max(1), (oof.argmax(1) == ytr).astype(float), target)
        ans = prob.max(1) >= t
        res["policies"][f"{target:.0%}"] = {"threshold": t, "coverage": float(ans.mean()),
                                           "acc_answered": float((prob.argmax(1)[ans] == yte[ans]).mean()) if ans.any() else float("nan")}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--max-dist", type=int, default=4)
    a = ap.parse_args(argv)
    from .features import features
    it = D.items(a.data)
    dup = D.clean_split(it, a.max_dist)
    Path(a.out).mkdir(exist_ok=True)
    Path(a.out, "removed_test_duplicates.txt").write_text(
        "\n".join(str(Path(p).relative_to(Path(a.data) / "PlantDoc-Dataset")) for p in dup["paths"]) + "\n")
    classes = sorted({x["label"] for x in it})
    tr = [x for x in it if x["split"] == "train"]; te = [x for x in it if x["split"] == "test"]
    cache = Path(a.data, "features.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True); F = dict(zip(z["paths"], z["X"]))
    else:
        F = {x["path"]: features(x["path"]) for x in it}
        np.savez_compressed(cache, paths=np.array(list(F)), X=np.stack(list(F.values())))
    Xtr = np.stack([F[x["path"]] for x in tr]); Xte = np.stack([F[x["path"]] for x in te])
    ytr = np.array([classes.index(x["label"]) for x in tr]); yte = np.array([classes.index(x["label"]) for x in te])
    best = None
    for C in (0.003, 0.01, 0.03, 0.1):
        oof = np.zeros((len(ytr), len(classes)))
        for f, (i, j) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Xtr, ytr)):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr[i], ytr[i])
            oof[np.ix_(j, m.classes_)] = m.predict_proba(Xtr[j])
        acc = (oof.argmax(1) == ytr).mean(); print(f"C={C}: cv acc {acc:.3f}", flush=True)
        if best is None or acc > best[0]:
            best = (acc, C, oof)
    _, C, oof = best
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr, ytr)
    prob = np.zeros((len(yte), len(classes))); prob[:, m.classes_] = m.predict_proba(Xte)
    np.savez_compressed(Path(a.out, "probs_cpu_baseline.npz"), prob=prob, y=yte, oof=oof, ytr=ytr, classes=classes)
    res = {"split": {"train": len(tr), "test_clean": len(te), "test_removed": dup["removed"],
                     "removed_with_label_conflict": dup["label_conflicts"], "max_hash_distance": a.max_dist,
                     "classes": len(classes)},
           "majority_class_acc": float((yte == np.bincount(ytr).argmax()).mean()),
           "cpu_baseline": {**evaluate(oof, ytr, prob, yte, classes, f"HSV+HOG logistic regression (C={C})"),
                            "cv_acc": float(best[0])}}
    Path(a.out, "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
