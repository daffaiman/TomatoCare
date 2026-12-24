"""D. Prediction cache tests (SHA-256 key, primitives, rerun, corruption)."""

import importlib
import unittest
from unittest.mock import patch

import numpy as np
import streamlit as st
from PIL import Image

from helpers import (
    AppTestCase,
    FakeModel,
    make_png,
    sha256_hex,
)

app = importlib.import_module("app")


class PredictionValidationTests(unittest.TestCase):

    def test_valid_prediction_accepts_finite_unit_values(self):
        valid_entries = [
            ("Tomato_healthy", 0.7, [0.7, 0.1, 0.1, 0.1]),
            ("Tomato_Late_blight", 0.0, [0.0, 0.0, 0.0, 0.0]),
            ("Tomato_Bacterial_spot", 1.0, [0.0, 0.0, 0.0, 1.0]),
        ]
        for entry in valid_entries:
            with self.subTest(entry=entry):
                self.assertTrue(app.is_valid_prediction(entry))

    def test_invalid_confidence_is_rejected(self):
        invalid_confidences = [
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.01,
            1.01,
            True,
            "0.7",
            None,
        ]
        for confidence in invalid_confidences:
            with self.subTest(confidence=confidence):
                self.assertFalse(
                    app.is_valid_prediction(
                        (
                            "Tomato_healthy",
                            confidence,
                            [0.7, 0.1, 0.1, 0.1],
                        )
                    )
                )

    def test_invalid_probabilities_are_rejected(self):
        invalid_probability_lists = [
            [float("nan"), 0.1, 0.1, 0.1],
            [float("inf"), 0.1, 0.1, 0.1],
            [-0.1, 0.4, 0.4, 0.3],
            [1.2, 0.0, 0.0, 0.0],
            [True, 0.1, 0.1, 0.1],
            ["0.7", 0.1, 0.1, 0.1],
            [0.7, 0.1, 0.1],
            [0.7, 0.1, 0.1, 0.1, 0.0],
            "0.7,0.1,0.1,0.1",
        ]
        for probabilities in invalid_probability_lists:
            with self.subTest(probabilities=probabilities):
                self.assertFalse(
                    app.is_valid_prediction(
                        ("Tomato_healthy", 0.7, probabilities)
                    )
                )


class CacheTests(AppTestCase):

    def setUp(self):
        super().setUp()
        self.content = make_png()
        self.file_hash = sha256_hex(self.content)

    def assert_valid_cache_entry(self, entry):
        self.assertIsInstance(entry, tuple)
        self.assertEqual(len(entry), 3)
        predicted_class, confidence, probabilities = entry
        self.assertIn(predicted_class, app.CLASS_NAMES)
        self.assertIsInstance(predicted_class, str)
        self.assertIsInstance(confidence, float)
        self.assertIsInstance(probabilities, list)
        self.assertEqual(len(probabilities), 4)
        for value in probabilities:
            self.assertIsInstance(value, float)
        # No PIL images, NumPy arrays, model objects or raw bytes stored.
        for value in (predicted_class, confidence, *probabilities):
            self.assertNotIsInstance(
                value, (Image.Image, np.ndarray, bytes, FakeModel)
            )

    def test_first_prediction_is_cached_and_rerun_reuses_it(self):
        self.upload("leaf.png", self.content)

        cache = self.at.session_state["prediction_cache"]
        self.assertEqual(set(cache.keys()), {self.file_hash})
        self.assert_valid_cache_entry(cache[self.file_hash])
        self.assertEqual(self.fake_model.predict_calls, 1)

        self.at.run()
        self.assert_no_app_exception()
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )

    def test_cache_hit_avoids_model_loading(self):
        self.upload("leaf.png", self.content)
        self.assertEqual(self.fake_model.predict_calls, 1)

        # Clear @st.cache_resource so a cache miss would have to call
        # keras.models.load_model(); cache hit must avoid it completely.
        st.cache_resource.clear()
        with patch(
            "keras.models.load_model",
            side_effect=AssertionError(
                "load_model must not run on a cache hit"
            ),
        ):
            self.at.run()
            self.assert_no_app_exception()
        self.assertEqual(self.fake_model.predict_calls, 1)

    def test_corrupted_cache_entries_are_recomputed_safely(self):
        self.upload("leaf.png", self.content)
        self.assertEqual(self.fake_model.predict_calls, 1)

        invalid_entries = [
            "corrupted",
            None,
            (123,),
            ("Unknown_class", 0.5, [0.25, 0.25, 0.25, 0.25]),
            ("Tomato_healthy", 0.5, [0.1, 0.1, 0.1]),
            ("Tomato_healthy", "high", [0.25, 0.25, 0.25, 0.25]),
            {"predicted_class": "Tomato_healthy"},
        ]

        for iteration, bad_entry in enumerate(invalid_entries, start=2):
            with self.subTest(entry=repr(bad_entry)):
                self.at.session_state["prediction_cache"][
                    self.file_hash
                ] = bad_entry
                self.at.run()
                self.assert_no_app_exception()
                # Each corrupted entry triggers exactly one new inference.
                self.assertEqual(
                    self.fake_model.predict_calls, iteration
                )
                self.assert_valid_cache_entry(
                    self.at.session_state["prediction_cache"][
                        self.file_hash
                    ]
                )
                self.assertEqual(
                    len(self.at.session_state["prediction_history"]), 1
                )

    def test_cache_preserved_when_history_cleared(self):
        self.upload("leaf.png", self.content)
        cache_before = dict(
            self.at.session_state["prediction_cache"]
        )

        self.clear_history()

        self.assertEqual(
            self.at.session_state["prediction_cache"], cache_before
        )
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 0
        )

        self.at.run()
        self.assertEqual(
            self.at.session_state["prediction_cache"], cache_before
        )
        self.assertEqual(self.fake_model.predict_calls, 1)

    def test_different_images_have_distinct_cache_entries(self):
        other = make_png((40, 40))
        self.upload("leaf_a.png", self.content)
        self.upload("leaf_b.png", other)

        cache = self.at.session_state["prediction_cache"]
        self.assertEqual(
            set(cache.keys()),
            {self.file_hash, sha256_hex(other)},
        )
        for entry in cache.values():
            self.assert_valid_cache_entry(entry)
        self.assertEqual(self.fake_model.predict_calls, 2)


if __name__ == "__main__":
    unittest.main()
