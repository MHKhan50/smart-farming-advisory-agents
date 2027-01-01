import numpy as np
from PIL import Image

from farmadvice import advisor
from farmadvice import pkcrops as P


def _img(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)).save(path)


def test_labels_from_folder_names():
    assert P.label("wheat", "Original/Wheat Blast/img1.jpg") == "Wheat blast"
    assert P.label("wheat", "Original Dataset/Leaf Blight/x.jpg") == "Wheat leaf blight"
    assert P.label("cotton", "SAR-CLD-2024/Original/Leaf Hopper Jasisds/a.jpg") == "Cotton jassid damage"
    assert P.label("cotton", "Original/Curl Virus/a.jpg") == "Cotton leaf curl virus"
    assert P.label("rice", "RiceLeafBD/Bacterial Leaf Blight/a.jpg") == "Rice bacterial leaf blight"
    assert P.label("rice", "RiceLeafBD/Healthy/a.jpg") == "Rice leaf"
    assert P.label("rice", "misc/unsorted/a.jpg") is None


def test_every_class_has_an_advice_card():
    assert all(name in advisor.CARDS for _, _, name in P.CLASSES)
    assert P.HEALTHY <= {name for _, _, name in P.CLASSES}


def test_augmented_copies_are_left_out(tmp_path):
    _img(tmp_path / "Original" / "Healthy Leaf" / "a.jpg", 1)
    _img(tmp_path / "Original" / "Wheat Blast" / "b.jpg", 2)
    _img(tmp_path / "Augmented Dataset" / "Wheat Blast" / "b_rot.jpg", 3)
    _img(tmp_path / "Original" / "Mystery" / "c.jpg", 4)
    title = "Disease Dataset of Wheat Original, Augmented, and Balanced for Deep Learning"
    _img(tmp_path / title / "Original Dataset" / "Leaf Blight" / "d.jpg", 9)
    _img(tmp_path / title / "Augmented Dataset" / "Leaf Blight" / "d_flip.jpg", 10)
    items, unknown = P.photos(tmp_path, "wheat")
    assert sorted(x["label"] for x in items) == ["Wheat blast", "Wheat leaf", "Wheat leaf blight"]
    assert unknown == ["Original/Mystery"]


def test_labels_from_a_csv_when_there_are_no_class_folders(tmp_path):
    _img(tmp_path / "images" / "r1.jpg", 5)
    _img(tmp_path / "images" / "r2.jpg", 6)
    (tmp_path / "labels.csv").write_text("image_name,disease\nr1.jpg,Brown Spot\nr2.jpg,Tungro Virus\n")
    items, _ = P.photos(tmp_path, "rice")
    assert sorted(x["label"] for x in items) == ["Rice brown spot", "Rice tungro virus"]


def test_near_duplicates_are_dropped(tmp_path):
    _img(tmp_path / "a.jpg", 7)
    im = Image.open(tmp_path / "a.jpg"); im.resize((80, 80)).save(tmp_path / "a_big.jpg")
    _img(tmp_path / "b.jpg", 8)
    items = [{"path": str(tmp_path / f), "label": "x"} for f in ("a.jpg", "a_big.jpg", "b.jpg")]
    kept, dropped = P.drop_near_duplicates(items)
    assert dropped == 1 and len(kept) == 2


def test_split_is_stratified_and_fixed():
    items = [{"path": f"{c}{i}", "label": c} for c in "ab" for i in range(20)]
    s1, s2 = P.split(items, seed=0), P.split(items, seed=0)
    assert s1 == s2
    assert len(s1["test"]) == 6 and len(s1["val"]) == 6 and len(s1["train"]) == 28
    assert {x["label"] for x in s1["test"]} == {"a", "b"}
    assert not {x["path"] for x in s1["test"]} & {x["path"] for x in s1["train"]}


def test_advice_for_a_v2_class():
    meta = {"classes": ["Wheat blast", "Wheat leaf", "Rice leaf"], "healthy": ["Wheat leaf", "Rice leaf"],
            "thresholds": {"80%": 0.4, "90%": 0.6}, "crops": ["wheat", "wheat", "rice"]}
    d = advisor.decide([0.9, 0.05, 0.05], meta)
    assert d["level"] == "sure" and d["urgent"] and d["v2"]
    msg = advisor.message(d, "ur-roman")
    assert "Gandum ka blast" in msg and "gandum, kapas, chawal" in msg
    unsure = advisor.decide([0.3, 0.35, 0.35], meta)
    assert unsure["level"] == "unsure" and unsure["urgent"]          # blast still possible
    assert "agronomist" in advisor.message(unsure, "en")
