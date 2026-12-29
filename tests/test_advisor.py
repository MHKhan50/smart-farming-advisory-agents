import json

import numpy as np
import pytest

from farmadvice.advisor import CARDS, TEXT, decide, message, preprocess
from farmadvice.data import HEALTHY

CLASSES = sorted(CARDS)
META = {"classes": CLASSES, "healthy": sorted(HEALTHY), "thresholds": {"70%": 0.11, "80%": 0.33, "90%": 0.58}}


def probs(top, p, second=None, q=0.0):
    v = np.full(len(CLASSES), (1 - p - q) / (len(CLASSES) - 1 - (second is not None)))
    v[CLASSES.index(top)] = p
    if second:
        v[CLASSES.index(second)] = q
    return v


def test_cards_cover_every_class_in_both_languages():
    assert len(CARDS) == 44 and set(HEALTHY) <= set(CARDS)          # 28 PlantDoc + 16 wheat, cotton, rice
    for c in CARDS.values():
        assert set(c["name"]) == set(c["steps"]) == set(TEXT)
        assert len(c["steps"]["en"]) == len(c["steps"]["ur-roman"])


def test_no_card_names_a_chemical_or_a_dose():
    text = json.dumps(CARDS).lower()
    for w in ("mancozeb", "chlorothalonil", "imidacloprid", "ml per", "g per litre", "gram per"):
        assert w not in text
    sick = [c for c in CARDS.values() if c["kind"] not in ("healthy", "virus", "virus (spread by whitefly)", "abiotic")]
    assert all("label" in c["steps"]["en"][-1] for c in sick)


def test_three_levels_follow_the_evaluated_thresholds():
    assert decide(probs("Tomato Septoria leaf spot", 0.7), META)["level"] == "sure"
    assert decide(probs("Tomato Septoria leaf spot", 0.4), META)["level"] == "probably"
    d = decide(probs("Tomato Septoria leaf spot", 0.2), META)
    assert d["level"] == "unsure" and "agronomist" in message(d)


def test_late_blight_is_urgent_even_when_unsure():
    assert decide(probs("Potato leaf late blight", 0.9), META)["urgent"]
    d = decide(probs("Potato leaf early blight", 0.3, "Potato leaf late blight", 0.25), META)
    assert d["level"] == "unsure" and d["urgent"] and message(d, "ur-roman").startswith("*FORAN*")


def test_roman_urdu_message_and_scope_warning():
    m = message(decide(probs("Tomato leaf yellow virus", 0.8), META), "ur-roman")
    assert "Ghaliban: Tamatar ka peela patta-murorh virus" in m and "Gandum, kapas ya chawal" in m
    assert "Safaid makhi" in m


def test_healthy_leaf_message_has_no_disease_chance():
    m = message(decide(probs("Tomato leaf", 0.8), META))
    assert "Healthy tomato leaf" in m and "diseased" not in m


def test_preprocess_matches_training_shape(tmp_path):
    from PIL import Image

    p = tmp_path / "leaf.jpg"
    Image.fromarray((np.random.rand(300, 500, 3) * 255).astype("uint8")).save(p)
    x = preprocess(p)
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32 and abs(float(x.mean())) < 3


def test_healthy_names_use_local_crop_words():
    assert CARDS["Apple leaf"]["name"]["ur-roman"] == "Sehatmand patta (seb)"
    assert CARDS["Bell_pepper leaf"]["name"]["en"] == "Healthy bell pepper leaf"
