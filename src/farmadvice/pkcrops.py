"""Wheat, cotton and rice: the crops Punjab farmers grow most, which PlantDoc does not cover.

Three public field datasets, all CC BY 4.0 on Mendeley Data. Only the original photos are used: the published
"augmented" copies are rotations and flips of the same photos, so putting them in training and testing would let
the same leaf be scored twice.

- Wheat: Disease Dataset of Wheat (Bangladesh fields; 1,603 photos, 5 classes), doi:10.17632/5gc7hwydwg.1
- Cotton: SAR-CLD-2024 (Bangladesh; 2,137 photos, 7 classes), doi:10.17632/b3jy2p6k8w.2
- Rice: RiceLeafBD (Bangladesh, labels checked by agronomists; 1,555 photos, 4 classes), doi:10.17632/kx9rx8p2mz.1

Folder names differ between datasets and versions, so classes are found by keywords in the folder path (below)
and every photo whose folder matches nothing is listed and left out, never guessed.
"""

from __future__ import annotations

import json
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATASETS = {
    "wheat": {"id": "5gc7hwydwg", "version": 1, "doi": "10.17632/5gc7hwydwg.1",
              "title": "Disease Dataset of Wheat: Original, Augmented, and Balanced for Deep Learning"},
    "cotton": {"id": "b3jy2p6k8w", "version": 2, "doi": "10.17632/b3jy2p6k8w.2",
               "title": "SAR-CLD-2024: A Comprehensive Dataset for Cotton Leaf Disease Detection"},
    "rice": {"id": "kx9rx8p2mz", "version": 1, "doi": "10.17632/kx9rx8p2mz.1",
             "title": "RiceLeafBD: A Real-Field Image Dataset for Rice Leaf Disease Detection and Classification"},
}

# (crop, regex on the lower-case folder path, class name). First match wins, so specific names come first.
CLASSES: List[Tuple[str, str, str]] = [
    ("wheat", r"black.?point", "Wheat black point"),
    ("wheat", r"fusarium|foot.?rot", "Wheat fusarium foot rot"),
    ("wheat", r"blast", "Wheat blast"),
    ("wheat", r"leaf.?blight|blight", "Wheat leaf blight"),
    ("wheat", r"healthy", "Wheat leaf"),
    ("cotton", r"bacterial", "Cotton bacterial blight"),
    ("cotton", r"curl", "Cotton leaf curl virus"),
    ("cotton", r"herbicide", "Cotton herbicide damage"),
    ("cotton", r"jas+i?d|hopper", "Cotton jassid damage"),
    ("cotton", r"redd", "Cotton leaf reddening"),
    ("cotton", r"variegat", "Cotton leaf variegation"),
    ("cotton", r"healthy", "Cotton leaf"),
    ("rice", r"bacterial|blb", "Rice bacterial leaf blight"),
    ("rice", r"brown.?spot", "Rice brown spot"),
    ("rice", r"tungro", "Rice tungro virus"),
    ("rice", r"healthy", "Rice leaf"),
]
HEALTHY = {"Wheat leaf", "Cotton leaf", "Rice leaf"}
IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUG = re.compile(r"augment|balanced|^aug$|^aug[_ -]", re.IGNORECASE)


def skipped(rel: str) -> bool:
    """True for photos in an augmented copy or macOS metadata. A folder is an augmented copy when its name says so
    and does not also say "original" (the archive's top folder repeats the dataset title, which names both)."""
    parts = Path(rel).parts[:-1]
    return any(p.lower() == "__macosx" or (AUG.search(p) and "original" not in p.lower()) for p in parts)


def label_text(crop: str, text: str) -> Optional[str]:
    for c, rx, name in CLASSES:
        if c == crop and re.search(rx, text.lower()):
            return name
    return None


def label(crop: str, rel_path: str) -> Optional[str]:
    """Class for a photo from the folders above it (not its file name), or None."""
    return label_text(crop, "/".join(Path(rel_path).parts[:-1]))


def photos(root: Path, crop: str) -> Tuple[List[Dict], List[str]]:
    """All original photos under root with their class; also the folders that matched no class."""
    out, unknown = [], set()
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in IMAGE or not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if skipped(rel):
            continue
        lab = label(crop, rel)
        if lab is None:
            unknown.add(str(Path(rel).parent))
            continue
        out.append({"path": str(p), "crop": crop, "label": lab})
    if not out:                                                    # labels in a CSV instead of folders
        out, unknown = _from_csv(Path(root), crop)
    return out, sorted(unknown)


def _from_csv(root: Path, crop: str) -> Tuple[List[Dict], set]:
    import csv

    files = {p.name: p for p in root.rglob("*") if p.suffix.lower() in IMAGE and not skipped(p.relative_to(root).as_posix())}
    out, unknown = [], set()
    for table in root.rglob("*.csv"):
        with open(table, newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                name = next((v for k, v in row.items() if k and re.search(r"file|image|name|path", k, re.IGNORECASE)
                             and v and Path(v).name in files), None)
                text = next((v for k, v in row.items() if k and re.search(r"label|class|disease|category", k,
                                                                           re.IGNORECASE) and v), None)
                if not name or not text:
                    continue
                lab = label_text(crop, text)
                if lab:
                    out.append({"path": str(files[Path(name).name]), "crop": crop, "label": lab})
                else:
                    unknown.add(text)
    return out, unknown


def drop_near_duplicates(items: List[Dict], max_dist: int = 4) -> Tuple[List[Dict], int]:
    """Keeps one photo of each group of near-identical photos (same leaf shot twice, or a resized copy), so the
    same leaf cannot be in both the training and the test split."""
    from .data import dhash

    kept, hashes, dropped = [], [], 0
    for it in items:
        h = dhash(it["path"])
        if any(bin(h ^ k).count("1") <= max_dist for k in hashes):
            dropped += 1
            continue
        hashes.append(h)
        kept.append(dict(it, hash=h))
    return kept, dropped


def split(items: List[Dict], seed: int = 0, test: float = 0.15, val: float = 0.15) -> Dict[str, List[Dict]]:
    """Stratified by class: about 70% train, 15% validation (thresholds), 15% test."""
    import random

    rng = random.Random(seed)
    by = {}
    for it in items:
        by.setdefault(it["label"], []).append(it)
    out = {"train": [], "val": [], "test": []}
    for lab in sorted(by):
        xs = by[lab][:]
        rng.shuffle(xs)
        n_te, n_va = max(1, round(len(xs) * test)), max(1, round(len(xs) * val))
        out["test"] += xs[:n_te]
        out["val"] += xs[n_te:n_te + n_va]
        out["train"] += xs[n_te + n_va:]
    return out


def _get(url: str, dest: Path, tries: int = 30) -> Path:
    """Downloads with resume: a dropped connection continues from where it stopped instead of starting again."""
    import time

    for attempt in range(tries):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"User-Agent": "farmadvice/0.2"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                if have and r.status != 206:                       # server ignored the range: start again
                    have = 0
                with open(dest, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            return dest
        except urllib.error.HTTPError as e:
            if e.code == 416:                                      # already complete
                return dest
            if e.code in (403, 404):
                raise
        except Exception as e:                                     # connection reset, timeout
            print(f"download interrupted ({e}); resuming ({attempt + 1}/{tries})", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"could not download {url}")


def _files(ds: Dict) -> List[Dict]:
    """Every file of a Mendeley dataset version through the public API, in the root and in every folder."""
    base = f"https://data.mendeley.com/public-api/datasets/{ds['id']}"

    def req(u):
        r = urllib.request.Request(u, headers={"Accept": "application/json", "User-Agent": "farmadvice/0.2"})
        return json.loads(urllib.request.urlopen(r, timeout=60).read())

    try:
        folders = [f["id"] for f in req(f"{base}/folders/{ds['version']}")]
    except Exception:
        folders = []
    out = []
    for fid in ["root"] + folders:
        out += req(f"{base}/files?folder_id={fid}&version={ds['version']}")
    return out


def download(crop: str, dest: Path) -> Path:
    """Downloads and unpacks one dataset into dest/<crop>. Tries the 'Download all' archive first, then each file
    through the public API."""
    ds, root = DATASETS[crop], Path(dest) / crop
    if root.exists() and any(root.rglob("*.jp*g")):
        return root
    root.mkdir(parents=True, exist_ok=True)
    archives = []
    try:
        archives.append(_get(f"https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/"
                             f"{ds['id']}-{ds['version']}.zip", root / "all.zip"))
    except Exception as e:
        print(f"{crop}: archive not available ({e}); downloading file by file")
        for f in _files(ds):
            url = (f.get("content_details") or {}).get("download_url")
            if url:
                archives.append(_get(url, root / f["filename"]))
    for a in archives:
        if zipfile.is_zipfile(a):
            with zipfile.ZipFile(a) as z:
                z.extractall(root / a.stem)
            a.unlink()
    for inner in list(root.rglob("*.zip")):                       # archives inside the archive
        if zipfile.is_zipfile(inner):
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.with_suffix(""))
            inner.unlink()
    return root
