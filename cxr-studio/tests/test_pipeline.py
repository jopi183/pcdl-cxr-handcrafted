import unittest
from io import BytesIO
import numpy as np
from PIL import Image
from core.engine import classify, load, read_image, MODELS, DIMS
from core.storage import ROOT, available
from core import reference
from plugins.preprocessing import PRESETS, apply


def inputs():
    out = BytesIO()
    Image.fromarray(
        np.random.default_rng(42).integers(0, 256, (279, 397), dtype="uint8")
    ).save(out, "PNG")
    yield out.getvalue()
    sample = ROOT / "assets" / "098.webp"
    if sample.exists():
        yield sample.read_bytes()


class PipelineTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(len(PRESETS), 12)
        for data in inputs():
            x, _ = read_image(data)
            np.testing.assert_array_equal(x, reference.read(BytesIO(data)))
            for i, settings in enumerate(PRESETS.values(), 1):
                np.testing.assert_array_equal(
                    apply(x, *settings)[1], reference.prep(x, i)
                )

    def test_models(self):
        self.assertTrue(available("LR"))
        for key in MODELS:
            if not available(key):
                continue
            b = load(key)
            for data in inputs():
                with self.subTest(key=key, length=len(data)):
                    result = classify(data, b)
                    expected = reference.predict_image(BytesIO(data), b)
                    self.assertEqual(result["label"], expected["label"].capitalize())
                    np.testing.assert_allclose(
                        result["values"], list(expected["scores"].values()), atol=1e-6
                    )
                    self.assertEqual(tuple(expected["dimensions"]), DIMS[key])
                    self.assertEqual(
                        sum(row["Retained"] for row in result["selected"]), DIMS[key][1]
                    )
                    np.testing.assert_array_equal(
                        result["processed"], expected["views"]["Processed"]
                    )

    def test_constant(self):
        x = np.full((64, 64), 100, dtype="uint8")
        np.testing.assert_array_equal(apply(x, "None", "Stretch")[1], x)

    def test_bad_image(self):
        with self.assertRaises(OSError):
            read_image(b"not an image")
