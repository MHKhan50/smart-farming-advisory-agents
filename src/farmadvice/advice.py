"""The advice layer. Given class probabilities, answer only when confident; otherwise refer the photo to an
agronomist. Evaluated at three levels of advice: crop, healthy vs diseased, and the exact disease.

Missed disease: a diseased leaf answered as healthy. This is the costly error for a farmer (no treatment)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Dict

import numpy as np


def levels(classes: Sequence[str], healthy: set, crop) -> Dict[str, np.ndarray]:
    return {"is_healthy": np.array([c in healthy for c in classes]), "crop": np.array([crop(c) for c in classes])}


def selective(prob: np.ndarray, y: np.ndarray, classes: Sequence[str], healthy: set, crop,
              coverages=(1.0, 0.8, 0.6, 0.4)) -> Dict:
    L = levels(classes, healthy, crop)
    pred = prob.argmax(1)
    conf = prob.max(1)
    # Health decision from summed probability, so a confident "some disease" counts even if the exact one is unsure.
    p_dis = prob[:, ~L["is_healthy"]].sum(1)
    order = np.argsort(-conf)
    out = {}
    for c in coverages:
        keep = order[: max(1, int(round(c * len(y))))]
        t, p = y[keep], pred[keep]
        dis_true = ~L["is_healthy"][t]
        out[f"{c:.0%}"] = {
            "n": len(keep),
            "disease_acc": float((p == t).mean()),
            "crop_acc": float((L["crop"][p] == L["crop"][t]).mean()),
            "health_acc": float(((p_dis[keep] >= .5) == dis_true).mean()),
            "missed_disease": float(((p_dis[keep] < .5) & dis_true).sum() / max(1, dis_true.sum())),
        }
    # Area under the risk-coverage curve (exact-disease error), lower is better.
    err = (pred[order] != y[order]).astype(float)
    out["aurc"] = float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))
    return out


def threshold_for(conf: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Lowest confidence threshold at which accuracy on answered items reaches target (from held-out train folds)."""
    o = np.argsort(-conf); acc = np.cumsum(correct[o]) / np.arange(1, len(o) + 1)
    ok = np.where(acc >= target)[0]
    return float(conf[o][ok.max()]) if len(ok) else 1.0
