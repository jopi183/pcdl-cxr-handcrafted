import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from core.reference import extract

PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def glcm(a, radius):
    matrix = graycomatrix(
        a // 8,
        [1, 2, 4],
        np.arange(4) * np.pi / 4,
        levels=32,
        symmetric=True,
        normed=True,
    )
    return matrix[:, :, 0, 0], {k: float(graycoprops(matrix, k).mean()) for k in PROPS}


def lbp(a, radius):
    m = local_binary_pattern(a, 8 * radius, radius, "uniform")
    return m, np.bincount(m.astype(int).ravel(), minlength=8 * radius + 2) / m.size


def hog(a, radius):
    _, views = extract(a, "H", visual=True)
    grad = cv2.magnitude(*[cv2.Sobel(a, cv2.CV_32F, x, 1 - x) for x in (1, 0)])
    return views["HOG"], grad


PLUGINS = {"GLCM": glcm, "LBP": lbp, "HOG": hog}
