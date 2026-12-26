import unittest
from streamlit.testing.v1 import AppTest
from core.storage import ROOT, available
from core.engine import MODELS


class InterfaceTest(unittest.TestCase):
    def test_menu(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        for page in [
            "Home",
            "Image laboratory",
            "Classification",
            "Model comparison",
            "About",
        ]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception)
            if page == "Model comparison":
                for view in ["Class errors", "Feature selection", "CPU cost"]:
                    app.main.radio[0].set_value(view).run()
                    self.assertFalse(app.exception)
            if not (ROOT / "assets" / "098.webp").exists():
                continue
            if page == "Image laboratory":
                app.radio(key="lab_mode").set_value("Feature maps").run()
                app.multiselect[0].set_value(["GLCM", "LBP", "HOG"]).run()
                self.assertFalse(app.exception)
                app.radio(key="lab_mode").set_value("All presets").run()
                self.assertFalse(app.exception)
            if page == "Classification":
                keys = [k for k in MODELS if available(k)]
                app.button[int(len(keys) > 1)].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(list(app.session_state.result[1]), keys)
