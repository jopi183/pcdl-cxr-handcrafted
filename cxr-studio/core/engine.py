from io import BytesIO
import time
import joblib
import numpy as np
from PIL import Image
from core.storage import restore
from core import reference as ref

MODELS = {
    "LR": "Logistic regression",
    "SVM": "Support vector machine",
    "KNN": "K-nearest neighbors",
}
NAMES = {"L": "LBP", "G": "GLCM", "H": "HOG"}
DIMS = {"LR": (26298, 13149), "SVM": (26370, 13185), "KNN": (26244, 26244)}


def read_image(data, size=224):
    with Image.open(BytesIO(data)) as image:
        w, h = image.size
        if w * h > 24000000 or min(w, h) < 16:
            raise ValueError(
                "Use a single radiograph between 16 pixels per side and 24 megapixels."
            )
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Choose a single-frame image.")
        gray = image.convert("L")
        gray.thumbnail((size, size))
        return np.asarray(gray), (w, h, image.format)


def load(key):
    bundle = joblib.load(restore(key))
    p, scales, indices, clf = bundle
    dims = sum(sc.n_features_in_ for sc in scales.values()), clf.n_features_in_
    if p != 8 or dims != DIMS[key] or list(clf.classes_) != [0, 1, 2]:
        raise ValueError("Model configuration mismatch.")
    return bundle


def selection(bundle):
    _, scales, indices, _ = bundle
    rows, offset = [], 0
    for k, sc in scales.items():
        n = sc.n_features_in_
        retained = (
            n
            if indices is None
            else int(((indices >= offset) & (indices < offset + n)).sum())
        )
        rows.append({"Block": NAMES[k], "Original": n, "Retained": retained})
        offset += n
    return rows


def classify(data, bundle):
    start = time.perf_counter()
    raw, _ = read_image(data)
    p, scales, indices, clf = bundle
    processed = ref.prep(raw, p)
    features, _ = ref.extract(processed, scales)
    x = ref.transform({k: v[None] for k, v in features.items()}, scales)
    z = ref.select(x, indices)
    label = int(clf.predict(z)[0])
    prob = hasattr(clf, "predict_proba")
    values = (clf.predict_proba(z) if prob else clf.decision_function(z))[0]
    return dict(
        label=ref.LABELS[label].capitalize(),
        values=values.tolist(),
        probability=prob,
        ms=1000 * (time.perf_counter() - start),
        selected=selection(bundle),
        processed=processed,
        raw=raw,
    )
