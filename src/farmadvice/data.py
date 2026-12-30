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
TREE = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/git/trees/master?recursive=1"
RAW = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/"
IMAGE = (".jpg", ".jpeg", ".png")


def _listing(read=None) -> List[Dict]:
    """Every train/test photo of the repository with its size, from one GitHub API call."""
    import json
    import urllib.request

    if read is None:
        def read(u):
            r = urllib.request.Request(u, headers={"User-Agent": "farmadvice/0.2", "Accept": "application/vnd.github+json"})
            return urllib.request.urlopen(r, timeout=60).read()
    tree = json.loads(read(TREE))
    return [{"path": t["path"], "size": t["size"]} for t in tree["tree"]
            if t["type"] == "blob" and t["path"].split("/")[0] in ("train", "test") and t["path"].lower().endswith(IMAGE)]


def _missing(files: List[Dict], p: Path) -> List[Dict]:
    return [f for f in files if not ((p / f["path"]).is_file() and (p / f["path"]).stat().st_size == f["size"])]


def fetch(root: str = "data", get=None, listing=None, workers: int = 6) -> Path:
    """The authors' photos, one file at a time. GitHub's zip archive cannot resume (it answers a range request with the
    whole file), so a dropped connection used to start a 600+ MB download again; here only the missing photos are
    fetched, and running it again continues where it stopped."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import quote

    from .pkcrops import _get

    p = Path(root) / "PlantDoc-Dataset"
    get = get or (lambda url, dest: _get(url, dest, tries=8))
    files = listing() if listing else _listing()
    for rnd in range(5):
        todo = _missing(files, p)
        if not todo:
            break
        print(f"PlantDoc: {len(files) - len(todo)}/{len(files)} photos present, fetching {len(todo)}", flush=True)

        def one(f):
            dest = p / f["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            part.unlink(missing_ok=True)
            try:
                get(RAW + quote(f["path"]), part)
                if part.stat().st_size == f["size"]:
                    part.rename(dest)
            except Exception:
                part.unlink(missing_ok=True)

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))
        if rnd:
            time.sleep(10)
    left = _missing(files, p)
    if left:
        raise RuntimeError(f"PlantDoc: {len(left)} photos could not be downloaded; run the same command again")
    print(f"PlantDoc: all {len(files)} photos present", flush=True)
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
