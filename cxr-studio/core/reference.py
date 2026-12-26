import numpy as np, cv2, joblib, time
from pathlib import Path
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from sklearn.preprocessing import normalize

LABELS = ["NORMAL", "BACTERIAL PNEUMONIA", "VIRAL PNEUMONIA"]
groups = ["", "G", "L", "H", "GL", "GH", "LH", "GLH"]


def read(path):
    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((224, 224))
        a = np.asarray(im)
    return a


def prep(a, p):
    n, h = divmod(p - 1, 4)
    if n == 1:
        a = cv2.GaussianBlur(a, (3, 3), 0.8)
    if n == 2:
        a = cv2.medianBlur(a, 3)
    if h == 1:
        a = cv2.equalizeHist(a)
    if h == 2:
        a = cv2.createCLAHE(2.0, (8, 8)).apply(a)
    if h == 3:
        l, u = np.percentile(a, [1, 99])
        if u > l:
            a = np.clip((a.astype(float) - l) * 255 / (u - l), 0, 255).astype("uint8")
    return a


def pad(a):
    y, x = 224 - np.array(a.shape)
    return np.pad(a, ((y // 2, y - y // 2), (x // 2, x - x // 2)), mode="edge")


def extract(a, g="GLH", visual=False):
    out = {}
    views = {}
    if "G" in g:
        m = graycomatrix(
            a // 8,
            [1, 2, 4],
            np.arange(4) * np.pi / 4,
            levels=32,
            symmetric=True,
            normed=True,
        )
        out["G"] = np.concatenate(
            [
                graycoprops(m, k).ravel()
                for k in [
                    "contrast",
                    "dissimilarity",
                    "homogeneity",
                    "energy",
                    "correlation",
                    "ASM",
                ]
            ]
        )
        views["GLCM"] = m[:, :, 0, 0]
    if "L" in g:
        hist = []
        for r in (1, 2, 3):
            b = local_binary_pattern(a, 8 * r, r, "uniform")
            hist.extend(
                np.bincount(b.astype(int).ravel(), minlength=8 * r + 2) / b.size
            )
            views["LBP"] = b
        out["L"] = hist
    if "H" in g:
        z = hog(
            pad(a),
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=visual,
        )
        if visual:
            z, views["HOG"] = z
        out["H"] = z
    return {k: np.asarray(v, np.float32) for k, v in out.items()}, views


def transform(x, sc):
    return np.hstack([normalize(s.transform(x[k])) for k, s in sc.items()])


def select(x, t):
    return x if t is None else x[:, t] if isinstance(t, np.ndarray) else t.transform(x)


def predict_image(image_path, bundle=None, visual=True):
    if bundle is None:
        bundle = joblib.load(Path(__file__).with_name("model.joblib"))
    start = time.perf_counter()
    p, sc, t, c = bundle
    raw = read(image_path)
    a = prep(raw, p)
    d, v = extract(a, "GLH" if visual else sc, visual)
    x = transform({k: b[None] for k, b in d.items()}, sc)
    z = select(x, t)
    i = int(c.predict(z)[0])
    scores = (
        c.predict_proba(z)[0]
        if hasattr(c, "predict_proba")
        else c.decision_function(z)[0]
    )
    return dict(
        label=LABELS[i],
        scores=dict(zip(LABELS, map(float, scores))),
        kind="Uncalibrated probabilities"
        if hasattr(c, "predict_proba")
        else "Decision scores",
        dimensions=[x.shape[1], z.shape[1]],
        seconds=time.perf_counter() - start,
        views={"Original": raw, "Processed": a, **v},
    )
