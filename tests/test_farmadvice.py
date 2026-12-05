import numpy as np
from PIL import Image

from farmadvice import data as D
from farmadvice.advice import selective, threshold_for


def test_crop_and_health_labels():
    assert D.crop("Bell_pepper leaf spot") == "bell" and D.crop("grape leaf black rot") == "grape"
    assert "Tomato leaf" in D.HEALTHY and "Tomato leaf late blight" not in D.HEALTHY


def test_dhash_finds_a_resized_copy(tmp_path):
    rng = np.random.default_rng(0)
    a = Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")); a.save(tmp_path / "a.png")
    a.resize((200, 200)).save(tmp_path / "b.png")
    Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")).save(tmp_path / "c.png")
    ha, hb, hc = (D.dhash(str(tmp_path / f)) for f in ("a.png", "b.png", "c.png"))
    assert bin(ha ^ hb).count("1") <= 4 < bin(ha ^ hc).count("1")


def test_clean_split_moves_leaked_test_items(tmp_path):
    im = Image.fromarray((np.random.default_rng(1).random((32, 32, 3)) * 255).astype("uint8"))
    im.save(tmp_path / "x.png"); im.save(tmp_path / "y.png")
    data = [{"path": str(tmp_path / "x.png"), "split": "train", "label": "Tomato leaf"},
            {"path": str(tmp_path / "y.png"), "split": "test", "label": "Tomato mold leaf"}]
    r = D.clean_split(data)
    assert r["removed"] == 1 and r["label_conflicts"] == 1 and data[1]["split"] == "test_dup"


def test_selective_and_missed_disease():
    classes = ["Tomato leaf", "Tomato mold leaf"]
    prob = np.array([[.9, .1], [.4, .6], [.8, .2]]); y = np.array([0, 1, 1])
    r = selective(prob, y, classes, {"Tomato leaf"}, D.crop, coverages=(1.0,))
    assert r["100%"]["missed_disease"] == 0.5 and r["100%"]["crop_acc"] == 1.0
    assert abs(r["100%"]["disease_acc"] - 2 / 3) < 1e-9


def test_threshold_reaches_target():
    conf = np.array([.9, .8, .7, .6]); ok = np.array([1, 1, 0, 0.])
    assert threshold_for(conf, ok, 1.0) == .8 and threshold_for(conf, ok, 0.6) == .7
