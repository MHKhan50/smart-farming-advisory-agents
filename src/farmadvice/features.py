"""CPU baseline features: an HSV colour histogram (leaf colour, lesions) and HOG on a 128x128 greyscale image (shape,
spot texture). A pretrained CNN (Kaggle notebook) replaces these; the advice layer is the same for both."""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.feature import hog


def features(path: str) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((128, 128), Image.BILINEAR)
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
    h, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(12, 4, 4), range=((0, 256), (0, 256), (0, 256)))
    h = (h / h.sum()).ravel()
    g = hog(np.asarray(im.convert("L")), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([np.sqrt(h), g]).astype(np.float32)
