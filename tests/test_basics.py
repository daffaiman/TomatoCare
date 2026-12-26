"""A. Basic checks: imports, compilation, structure, dependencies, model."""

import hashlib
import importlib
import importlib.metadata
import sys
import unittest
from pathlib import Path

import keras
import numpy
import requests
import streamlit
import tensorflow
import tomllib
from PIL import Image

from helpers import APP_PATH, MODEL_PATH, ROOT

MODEL_SHA256 = (
    "bf901d88a6b5387b5078dff8c7d3508b4281c3dd667aebd244a925c156c8d1bf"
)
MODEL_SIZE = 197878855
RELEASE_URL = (
    "https://github.com/daffaiman/TomatoCare/"
    "releases/download/v2.0.0/resnet50_tomato_clean_final.keras"
)


class BasicsTests(unittest.TestCase):

    def test_required_libraries_import(self):
        for module, expected in (
            (streamlit, "1.68.0"),
            (tensorflow, "2.22.0"),
            (keras, "3.15.1"),
            (numpy, "2.4.6"),
            (Image, "11.3.0"),
            (requests, "2.34.2"),
        ):
            with self.subTest(module=module.__name__):
                self.assertEqual(module.__version__, expected)

    def test_python_files_compile(self):
        files = [ROOT / "app.py"] + sorted((ROOT / "tests").glob("*.py"))
        self.assertGreaterEqual(len(files), 5)
        for path in files:
            with self.subTest(file=path.name):
                source = path.read_text(encoding="utf-8")
                compile(source, str(path), "exec")

    def test_project_structure(self):
        required = [
            "app.py",
            "README.md",
            "MODEL_SETUP.md",
            "DEPLOYMENT.md",
            "requirements.txt",
            ".gitignore",
            ".streamlit/config.toml",
            "tests/helpers.py",
            "tests/test_basics.py",
            "tests/test_image_upload.py",
            "tests/test_prediction.py",
            "tests/test_cache.py",
            "tests/test_history_clear.py",
            "tests/test_ui.py",
        ]
        for rel in required:
            with self.subTest(path=rel):
                self.assertTrue((ROOT / rel).is_file(), rel)

    def test_requirements_match_installed_versions(self):
        raw_requirements = (ROOT / "requirements.txt").read_bytes()
        self.assertFalse(
            raw_requirements.startswith(b"\xef\xbb\xbf"),
            "requirements.txt must not have a UTF-8 BOM",
        )
        lines = [
            line.strip()
            for line in (ROOT / "requirements.txt").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip() and not line.startswith("#")
        ]
        self.assertEqual(len(lines), 6)
        for line in lines:
            name, version = line.split("==")
            with self.subTest(package=name):
                self.assertEqual(
                    importlib.metadata.version(name), version
                )

    def test_model_path_is_absolute_and_file_matches_release(self):
        app = importlib.import_module("app")

        self.assertTrue(app.MODEL_PATH.is_absolute())
        self.assertEqual(app.MODEL_PATH, MODEL_PATH)
        self.assertEqual(app.MODEL_RELEASE_URL, RELEASE_URL)
        self.assertTrue(MODEL_PATH.is_file())

        self.assertEqual(MODEL_PATH.stat().st_size, MODEL_SIZE)
        digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, MODEL_SHA256)

    def test_model_loads_and_has_four_output_neurons(self):
        streamlit.cache_resource.clear()
        app = importlib.import_module("app")
        model = keras.models.load_model(app.MODEL_PATH, compile=False)

        self.assertEqual(model.input_shape, (None, 224, 224, 3))
        self.assertEqual(model.output_shape, (None, 4))
        self.assertEqual(len(model.layers), 179)
        self.assertEqual(model.layers[-1].units, 4)
        self.assertEqual(
            model.layers[-1].activation.__name__, "softmax"
        )
        self.assertEqual(
            [layer.name for layer in model.layers[-4:]],
            [
                "global_average_pooling2d",
                "dense",
                "dropout",
                "dense_1",
            ],
        )

    def test_streamlit_config_matches_upload_limit(self):
        app = importlib.import_module("app")
        config = tomllib.loads(
            (ROOT / ".streamlit" / "config.toml").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(config["server"]["maxUploadSize"], 10)
        self.assertEqual(app.MAX_UPLOAD_SIZE_MB, 10)
        self.assertEqual(app.MAX_UPLOAD_SIZE_BYTES, 10 * 1024 * 1024)

    def test_class_names_and_verified_mapping(self):
        app = importlib.import_module("app")
        self.assertEqual(
            app.CLASS_NAMES,
            [
                "Tomato_healthy",
                "Tomato_Early_blight",
                "Tomato_Late_blight",
                "Tomato_Bacterial_spot",
            ],
        )
        self.assertEqual(len(app.CLASS_LABELS), 4)
        self.assertEqual(len(app.DISEASE_INFO), 4)
        self.assertEqual(
            [app.CLASS_LABELS[name] for name in app.CLASS_NAMES],
            ["Healthy", "Early Blight", "Late Blight", "Bacterial Spot"],
        )


if __name__ == "__main__":
    unittest.main()
