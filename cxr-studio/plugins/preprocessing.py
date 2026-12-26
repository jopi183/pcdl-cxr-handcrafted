"""Pure image plugins. Registration order defines the study presets."""

import cv2
import numpy as np


def identity(a, **kw):
    return a


def gaussian(a, kernel=3, sigma=0.8, **kw):
    return cv2.GaussianBlur(a, (kernel, kernel), sigma)


def median(a, kernel=3, **kw):
    return cv2.medianBlur(a, kernel)


def clahe(a, clip=2.0, tiles=8, **kw):
    return cv2.createCLAHE(clip, (tiles, tiles)).apply(a)


def stretch(a, limits=(1, 99), **kw):
    lo, hi = np.percentile(a, limits)
    if hi <= lo:
        return a
    return np.clip((a.astype(float) - lo) * 255 / (hi - lo), 0, 255).astype("uint8")


FILTERS = {"None": identity, "Gaussian": gaussian, "Median": median}
CONTRAST = {
    "None": identity,
    "Equalization": lambda a, **kw: cv2.equalizeHist(a),
    "CLAHE": clahe,
    "Stretch": stretch,
}
PRESETS = {
    f"P{i + 1:02}": pair
    for i, pair in enumerate((f, c) for f in FILTERS for c in CONTRAST)
}


def apply(a, f, c, **kw):
    filtered = FILTERS[f](a, **kw)
    return filtered, CONTRAST[c](filtered, **kw)
