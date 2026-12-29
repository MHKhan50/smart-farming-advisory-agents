"""PlantDoc (Singh et al., 2020, CODS-COMAD; CC BY 4.0): 2,576 field photos of leaves, 13 crops, 27 classes
(healthy and diseased). Downloaded from the authors' GitHub repository into data/; never committed.

The official split leaks: some test photos are also in train, a few under a different label. `clean_split` removes
every test photo whose perceptual hash is within a small distance of a train photo, and reports what it removed."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

REPO = "https://github.com/pratikkayal/PlantDoc-Dataset.git"
HEALTHY = {"Apple leaf", "Bell_pepper leaf", "Blueberry leaf", "Cherry leaf", "Peach leaf", "Raspberry leaf",
           "Soyabean leaf", "Strawberry leaf", "Tomato leaf", "grape leaf"}


ARCHIVE = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"


def fetch(root: str = "data") -> Path:
    """The authors' repository as a zip archive, downloaded with resume (a git clone of 1.9 GB cannot resume after a
    dropped connection)."""
    p = Path(root) / "PlantDoc-Dataset"
    if (p / "train").is_dir() and (p / "test").is_dir():
        return p
    import shutil
    import zipfile

    from .pkcrops import _get

    p.parent.mkdir(parents=True, exist_ok=True)
    z = _get(ARCHIVE, Path(root) / "plantdoc.zip")
    with zipfile.ZipFile(z) as f:
        f.extractall(root)
    if p.exists():
        shutil.rmtree(p)
    (Path(root) / "PlantDoc-Dataset-master").rename(p)
    z.unlink()
    return p


def crop(label: str) -> str:
    return label.split()[0].split("_")[0].lower()


def items(root: str = "data") -> List[Dict]:
    base = fetch(root); out = []
    for split in ("train", "test"):
        for d in sorted((base / split).iterdir()):
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    out.append({"path": str(f), "split": split, "label": d.name, "crop": crop(d.name),
                                "healthy": d.name in HEALTHY})
    return out


def dhash(path: str, size: int = 8) -> int:
    """Difference hash: 64 bits from the sign of horizontal gradients of a 9x8 greyscale thumbnail."""
    im = np.asarray(Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (im[:, 1:] > im[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def clean_split(data: List[Dict], max_dist: int = 4) -> Dict:
    for x in data:
        x["hash"] = dhash(x["path"])
    tr = np.array([x["hash"] for x in data if x["split"] == "train"], dtype=np.uint64)
    tr_lab = [x["label"] for x in data if x["split"] == "train"]
    removed, conflict = [], 0
    for x in data:
        if x["split"] != "test":
            continue
        d = np.array([bin(int(h) ^ x["hash"]).count("1") for h in tr])
        j = int(d.argmin())
        if d[j] <= max_dist:
            x["split"] = "test_dup"; removed.append(x["path"]); conflict += tr_lab[j] != x["label"]
    return {"removed": len(removed), "label_conflicts": conflict, "paths": removed}
