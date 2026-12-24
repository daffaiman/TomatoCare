"""Tests for prediction history clearing behavior in app.py.

Run with:
    python -m unittest discover -s tests -v
"""

import hashlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def make_png(color=(60, 120, 55)):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeModel:
    """Counts inference calls and verifies ResNet50 input shape."""

    def __init__(self):
        self.predict_calls = 0

    def predict(self, processed_image, verbose=0):
        self.predict_calls += 1
        assert processed_image.shape == (1, 224, 224, 3)
        return np.array([[0.05, 0.15, 0.70, 0.10]], dtype=np.float32)


class HistoryClearTests(unittest.TestCase):

    def setUp(self):
        st.cache_resource.clear()
        self.fake_model = FakeModel()
        patcher = patch(
            "keras.models.load_model", return_value=self.fake_model
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.image_a = make_png((60, 120, 55))
        self.image_b = make_png((150, 40, 40))
        self.hash_a = hashlib.sha256(self.image_a).hexdigest()
        self.hash_b = hashlib.sha256(self.image_b).hexdigest()

        self.at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertFalse(self.at.exception)

    def upload(self, name, content):
        """Simulate an explicit file selection (fresh upload file_id)."""
        self.at.file_uploader[0].set_value(
            (name, content, "image/png")
        ).run()
        self.assertFalse(self.at.exception)

    def clear_history(self):
        self.at.button(key="clear_history").click().run()
        self.assertFalse(self.at.exception)

    def assert_state(self, history_len, processed_files, cache_hashes):
        self.assertEqual(
            len(self.at.session_state["prediction_history"]),
            history_len,
        )
        self.assertEqual(
            self.at.session_state["processed_files"],
            set(processed_files),
        )
        self.assertEqual(
            set(self.at.session_state["prediction_cache"].keys()),
            set(cache_hashes),
        )

    def test_clear_history_resets_dedup_and_preserves_cache(self):
        self.upload("leaf_a.png", self.image_a)
        self.assert_state(1, [self.hash_a], [self.hash_a])
        self.assertEqual(self.fake_model.predict_calls, 1)

        self.clear_history()

        self.assert_state(0, [], [self.hash_a])
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(len(self.at.error), 0, [e.value for e in self.at.error])
        # Result panel still shows the prediction from cache.
        self.assertIn(
            "Late Blight",
            " ".join(m.value for m in self.at.markdown),
        )

    def test_reruns_after_clear_do_not_reinsert_history(self):
        self.upload("leaf_a.png", self.image_a)
        self.clear_history()

        for _ in range(3):
            self.at.run()
            self.assertFalse(self.at.exception)
            self.assert_state(0, [], [self.hash_a])
            self.assertEqual(self.fake_model.predict_calls, 1)

    def test_reupload_same_image_is_recorded_again_from_cache(self):
        self.upload("leaf_a.png", self.image_a)
        self.clear_history()
        self.assert_state(0, [], [self.hash_a])

        # Explicit re-upload of the exact same bytes gets a new file_id.
        self.upload("leaf_a.png", self.image_a)

        self.assert_state(1, [self.hash_a], [self.hash_a])
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            self.at.session_state["prediction_history"][0]["Nama Gambar"],
            "leaf_a.png",
        )

        # Rerun of that new upload must not duplicate the entry.
        self.at.run()
        self.assertFalse(self.at.exception)
        self.assert_state(1, [self.hash_a], [self.hash_a])
        self.assertEqual(self.fake_model.predict_calls, 1)

    def test_multiple_images_clear_and_explicit_reupload(self):
        self.upload("leaf_a.png", self.image_a)
        self.upload("leaf_b.png", self.image_b)
        self.assert_state(
            2, [self.hash_a, self.hash_b], [self.hash_a, self.hash_b]
        )
        self.assertEqual(self.fake_model.predict_calls, 2)

        self.clear_history()
        self.assert_state(
            0, [], [self.hash_a, self.hash_b]
        )

        # Rerun with image B still active: no automatic history entry.
        self.at.run()
        self.assert_state(
            0, [], [self.hash_a, self.hash_b]
        )
        self.assertEqual(self.fake_model.predict_calls, 2)

        # Explicit re-upload of image A records it again from cache.
        self.upload("leaf_a.png", self.image_a)
        self.assert_state(
            1, [self.hash_a], [self.hash_a, self.hash_b]
        )
        self.assertEqual(
            self.at.session_state["prediction_history"][0]["Nama Gambar"],
            "leaf_a.png",
        )
        self.assertEqual(self.fake_model.predict_calls, 2)

    def test_clear_history_removes_button_and_shows_empty_state(self):
        self.upload("leaf_a.png", self.image_a)
        self.clear_history()

        self.assertNotIn(
            "clear_history",
            [button.key for button in self.at.button],
        )
        self.assertIn(
            "Belum ada riwayat prediksi",
            " ".join(m.value for m in self.at.info),
        )


if __name__ == "__main__":
    unittest.main()
