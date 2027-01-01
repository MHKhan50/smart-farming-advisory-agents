"""Leaf photo in, advice out: the farmer-facing layer on top of the research model.

    python -m farmadvice.advisor leaf.jpg                   # English
    python -m farmadvice.advisor leaf.jpg --lang ur-roman   # Roman Urdu, ready to paste into WhatsApp

Model: the 3-seed EfficientNet-B0 ensemble from the GPU study, exported to ONNX (Space MHkhan50/leaf-check), run
locally with onnxruntime; the class list and the advice thresholds come from the same export (meta.js), so the
decision here is the one evaluated in the README:
- top probability >= the 90% threshold: name the disease (answers this confident were right 90% of the time);
- >= the 80% threshold: "probably", confirm with an agronomist;
- below: do not name a disease; refer the photo to an agronomist.
Late blight is always marked urgent. Advice cards (advice_cards.json) give first steps that do not need a
chemical; for sprays they send the farmer to an agronomist or registered dealer and the product label.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Dict, List

import numpy as np

SPACE = "MHkhan50/leaf-check"
CARDS = json.loads((Path(__file__).with_name("advice_cards.json")).read_text(encoding="utf-8"))
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

TEXT = {
    "en": {"sure": "Likely: {n}", "probably": "Probably: {n} (please confirm with an agronomist)",
           "unsure": "Not sure. The photo was not clear enough to name a disease; please show the plant to an agronomist.",
           "healthy_p": "Chance the leaf is diseased: {p}%", "steps": "What to do", "urgent": "URGENT",
           "tip": "For a better answer: one leaf, in daylight, filling the photo, both spots and healthy part visible.",
           "scope": "This model knows 13 crops (tomato, potato, maize, pepper, apple, grape and others). It has not "
                    "been trained on wheat, cotton or rice.",
           "scope2": "This model knows wheat, cotton, rice and 13 other crops (tomato, potato, maize, pepper, apple, "
                     "grape and others)."},
    "ur-roman": {"sure": "Ghaliban: {n}", "probably": "Shayad: {n} (agronomist se tasdeeq karwa lein)",
                 "unsure": "Pakka nahi keh sakte. Tasveer se bimari ka naam batana mumkin nahi; poda kisi agronomist "
                           "ko dikhayein.",
                 "healthy_p": "Patte ke bimar hone ka imkaan: {p}%", "steps": "Kya karein", "urgent": "FORAN",
                 "tip": "Behtar jawab ke liye: ek patta, din ki roshni mein, poori tasveer mein, dhabbe aur sehatmand "
                        "hissa dono nazar aayein.",
                 "scope": "Ye model 13 faslein pehchanta hai (tamatar, aalu, makai, mirch, seb, angoor waghera). "
                          "Gandum, kapas ya chawal pe train nahi hua.",
                 "scope2": "Ye model gandum, kapas, chawal aur 13 aur faslein (tamatar, aalu, makai, mirch, seb, "
                           "angoor waghera) pehchanta hai."},
}


# Urdu script messages; the advice cards themselves are in English and Roman Urdu
TEXT_EXTRA = {
    "ur": {"sure": "غالباً: {n}", "probably": "شاید: {n} (ماہرِ زراعت سے تصدیق کروا لیں)",
           "unsure": "پکا نہیں کہہ سکتے۔ تصویر سے بیماری کا نام بتانا ممکن نہیں؛ پودا کسی ماہرِ زراعت کو دکھائیں۔",
           "healthy_p": "پتے کے بیمار ہونے کا امکان: {p}%", "steps": "کیا کریں", "urgent": "فوراً",
           "tip": "بہتر جواب کے لیے: ایک پتا، دن کی روشنی میں، پوری تصویر میں، دھبے اور صحت مند حصہ دونوں نظر آئیں۔",
           "scope": "یہ ماڈل 13 فصلیں پہچانتا ہے (ٹماٹر، آلو، مکئی، مرچ، سیب، انگور وغیرہ)۔ گندم، کپاس یا چاول پر تربیت نہیں ہوئی۔",
           "scope2": "یہ ماڈل گندم، کپاس، چاول اور 13 اور فصلیں (ٹماٹر، آلو، مکئی، مرچ، سیب، انگور وغیرہ) پہچانتا ہے۔"},
}


def load(cache: str = None):
    """Downloads the ONNX ensemble and meta.js from the Space once (about 50 MB), then works offline."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    onnx = hf_hub_download(SPACE, "plantdoc_effb0_ensemble.onnx", repo_type="space", cache_dir=cache)
    js = Path(hf_hub_download(SPACE, "meta.js", repo_type="space", cache_dir=cache)).read_text()
    meta = json.loads(js.split("=", 1)[1].strip().rstrip(";"))
    return ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]), meta


def preprocess(path) -> np.ndarray:
    """Same as training: shorter side to 288, centre crop 256, ImageNet mean/std, NCHW float32."""
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = 288 / min(w, h)
    im = im.resize((int(w * s) if w > h else 288, int(h * s) if h > w else 288), Image.BILINEAR)
    w, h = im.size
    left, top = round((w - 256) / 2), round((h - 256) / 2)
    x = (np.asarray(im.crop((left, top, left + 256, top + 256)), np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def decide(probs: Sequence[float], meta: Dict) -> Dict:
    p = np.asarray(probs, float)
    k = int(p.argmax())
    th = meta["thresholds"]
    level = "sure" if p[k] >= th["90%"] else "probably" if p[k] >= th["80%"] else "unsure"
    healthy = set(meta["healthy"])
    p_dis = float(sum(v for c, v in zip(meta["classes"], p) if c not in healthy))
    cls = meta["classes"][k]
    # late blight is urgent even when the model is unsure between it and something milder
    late = [c for c in meta["classes"] if "late blight" in c or c == "Wheat blast"]
    urgent = CARDS[cls]["urgent"] if level != "unsure" else any(
        p[meta["classes"].index(c)] >= 0.2 for c in late)
    return {"class": cls, "p": float(p[k]), "level": level, "p_diseased": p_dis, "urgent": bool(urgent),
            "v2": "wheat" in meta.get("crops", []),
            "top3": [(meta["classes"][i], float(p[i])) for i in np.argsort(-p)[:3]]}


def message(d: Dict, lang: str = "en") -> str:
    t = TEXT[lang] if lang in TEXT else TEXT_EXTRA[lang]
    cl = lang if lang in ("en", "ur-roman") else "ur-roman"  # advice cards are in English and Roman Urdu
    lines: List[str] = []
    if d["urgent"]:
        lines.append(f"*{t['urgent']}*")
    if d["level"] == "unsure":
        lines.append(t["unsure"])
        if d["urgent"]:
            lines.append(CARDS["Potato leaf late blight"]["steps"][cl][0] if not d.get("v2") else
                         {"en": "It may be a fast-spreading disease (late blight or wheat blast): show the plant to "
                                "an agronomist today.",
                          "ur-roman": "Ye tezi se phailne wali bimari (late blight ya gandum ka blast) ho sakti hai: "
                                      "aaj hi poda agronomist ko dikhayein."}[cl])
    else:
        card = CARDS[d["class"]]
        lines.append(t[d["level"]].format(n=card["name"][cl]))
        if card["kind"] != "healthy":
            lines.append(t["healthy_p"].format(p=round(d["p_diseased"] * 100)))
        lines.append(f"\n{t['steps']}:")
        lines += [f"- {s}" for s in card["steps"][cl]]
    lines += ["", t["tip"], t["scope2" if d.get("v2") else "scope"]]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="farmadvice.advisor")
    ap.add_argument("photos", nargs="*", help="leaf photos (jpg/png)")
    ap.add_argument("--examples", action="store_true",
                    help="run the 3 test photos from the demo and check the result matches the exported model")
    ap.add_argument("--lang", default="en", choices=list(TEXT) + list(TEXT_EXTRA))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    missing = [p for p in a.photos if not Path(p).is_file()]
    if missing or not (a.photos or a.examples):
        ap.error(f"no such photo: {missing[0]}" if missing else "give a leaf photo, or --examples")
    sess, meta = load()
    if a.examples:
        from huggingface_hub import hf_hub_download

        worst = 0.0
        for ex, ref in zip(meta["examples"], meta["reference_probs"]):
            ph = hf_hub_download(SPACE, ex["file"], repo_type="space")
            probs = sess.run(None, {"image": preprocess(ph)})[0][0]
            worst = max(worst, float(np.abs(np.asarray(probs) - np.asarray(ref)).max()))
            print(f"== {ex['file']} (true label: {ex['label']})\n{message(decide(probs, meta), a.lang)}\n")
        print(f"Check against the exported model: largest probability difference {worst:.4f} "
              + ("(OK)" if worst < 0.05 else "(TOO LARGE: preprocessing differs from training)"))
    for ph in a.photos:
        probs = sess.run(None, {"image": preprocess(ph)})[0][0]
        d = decide(probs, meta)
        print(json.dumps(d, indent=2) if a.json else f"== {ph}\n{message(d, a.lang)}\n")


if __name__ == "__main__":
    main()
