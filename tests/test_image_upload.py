"""Tests for image upload validation and error handling in app.py.

Run with:
    python -m unittest discover -s tests -v
"""

import hashlib
import io
import struct
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
MAX_UPLOAD_SIZE_MB = 10


def make_png(size=(32, 32), mode="RGB"):
    buffer = io.BytesIO()
    color = 80 if mode == "L" else (60, 120, 55, 255) if mode == "RGBA" else (60, 120, 55)
    Image.new(mode, size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def make_jpeg(size=(32, 32)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (60, 120, 55)).save(buffer, format="JPEG")
    return buffer.getvalue()


def make_corrupted_bytes():
    return b"\x89PNG\r\n\x1a\n" + b"this is not a valid PNG image stream"


def make_truncated_png():
    data = make_png((64, 64))
    return data[: len(data) // 2]


def make_oversized_bytes():
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00" * (MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 1)
    )


def make_decompression_bomb_png(width=6000, height=6000):
    """Small PNG file whose header declares more pixels than allowed."""

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(
                ">I", zlib.crc32(kind + payload) & 0xFFFFFFFF
            )
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" + b"\x00" * (width * 3))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


class FakeModel:
    """Counts inference calls and verifies ResNet50 input shape."""

    def __init__(self):
        self.predict_calls = 0

    def predict(self, processed_image, verbose=0):
        self.predict_calls += 1
        assert processed_image.shape == (1, 224, 224, 3)
        return np.array([[0.05, 0.15, 0.70, 0.10]], dtype=np.float32)


class ImageUploadTests(unittest.TestCase):

    def setUp(self):
        st.cache_resource.clear()
        self.fake_model = FakeModel()
        patcher = patch(
            "keras.models.load_model", return_value=self.fake_model
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertFalse(self.at.exception)

    def error_messages(self):
        return [element.value for element in self.at.error]

    def assert_rejected_without_prediction(self, expected_text):
        self.assertFalse(self.at.exception)
        self.assertTrue(
            any(expected_text in message for message in self.error_messages()),
            self.error_messages(),
        )
        self.assertEqual(len(self.at.success), 0)
        self.assertEqual(len(self.at.session_state["prediction_history"]), 0)
        self.assertEqual(len(self.at.session_state["prediction_cache"]), 0)
        self.assertEqual(self.fake_model.predict_calls, 0)

    def test_uploader_enforces_size_limit_in_browser(self):
        self.assertEqual(
            self.at.file_uploader[0].max_upload_size_mb,
            MAX_UPLOAD_SIZE_MB,
        )

    def test_valid_png_upload_predicts_and_caches(self):
        content = make_png()
        self.at.file_uploader[0].upload("leaf.png", content).run()

        self.assertFalse(self.at.exception)
        self.assertEqual(len(self.at.error), 0)
        self.assertEqual(len(self.at.success), 1)
        self.assertEqual(self.fake_model.predict_calls, 1)

        file_hash = hashlib.sha256(content).hexdigest()
        self.assertIn(
            file_hash, self.at.session_state["prediction_cache"]
        )
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )
        self.assertIn(
            "Late Blight",
            " ".join(m.value for m in self.at.markdown),
        )

        # Rerun must reuse the cached prediction.
        self.at.run()
        self.assertFalse(self.at.exception)
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )

    def test_rgba_grayscale_and_jpeg_are_converted_to_rgb(self):
        for filename, content in (
            ("rgba.png", make_png(mode="RGBA")),
            ("gray.png", make_png(mode="L")),
            ("leaf.jpg", make_jpeg()),
        ):
            with self.subTest(filename=filename):
                st.cache_resource.clear()
                at = AppTest.from_file(
                    APP_PATH, default_timeout=30
                ).run()
                at.file_uploader[0].upload(filename, content).run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0, [e.value for e in at.error])
                self.assertEqual(len(at.success), 1)
                self.assertEqual(
                    len(at.session_state["prediction_history"]), 1
                )

    def test_corrupted_image_is_rejected_gracefully(self):
        self.at.file_uploader[0].upload(
            "broken.png", make_corrupted_bytes()
        ).run()
        self.assert_rejected_without_prediction("Gambar tidak valid")

    def test_truncated_image_is_rejected_gracefully(self):
        self.at.file_uploader[0].upload(
            "truncated.png", make_truncated_png()
        ).run()
        self.assert_rejected_without_prediction("Gambar tidak valid")

    def test_empty_file_is_rejected_gracefully(self):
        self.at.file_uploader[0].upload("empty.png", b"").run()
        self.assert_rejected_without_prediction("kosong")

    def test_oversized_file_is_rejected_gracefully(self):
        self.at.file_uploader[0].upload(
            "huge.png", make_oversized_bytes()
        ).run()
        self.assert_rejected_without_prediction("melebihi batas 10 MB")

    def test_decompression_bomb_is_rejected_gracefully(self):
        self.at.file_uploader[0].upload(
            "bomb.png", make_decompression_bomb_png()
        ).run()
        self.assert_rejected_without_prediction("Gambar tidak valid")

    def test_valid_upload_recovers_after_invalid_upload(self):
        self.at.file_uploader[0].upload(
            "broken.png", make_corrupted_bytes()
        ).run()
        self.assert_rejected_without_prediction("Gambar tidak valid")

        self.at.file_uploader[0].upload("leaf.png", make_png()).run()
        self.assertFalse(self.at.exception)
        self.assertEqual(len(self.at.error), 0, [e.value for e in self.at.error])
        self.assertEqual(len(self.at.success), 1)
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )


if __name__ == "__main__":
    unittest.main()
