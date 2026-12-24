"""C. Prediction tests: preprocessing, probabilities, argmax, class order."""

import importlib
import unittest
from unittest.mock import patch

import numpy as np
import streamlit as st
from keras.applications.resnet50 import preprocess_input
from PIL import Image
from streamlit.testing.v1 import AppTest

from helpers import (
    APP_PATH,
    DATASET_PATH,
    DATASET_SKIP_REASON,
    AppTestCase,
    FakeModel,
    make_png,
    sha256_hex,
)

app = importlib.import_module("app")

DATASET_EXPECTED = {
    "Tomato_healthy": 0,
    "Tomato_Early_blight": 1,
    "Tomato_Late_blight": 2,
    "Tomato_Bacterial_spot": 3,
}


class PredictionUnitTests(unittest.TestCase):

    def test_preprocess_image_shape_dtype_and_resnet50_centering(self):
        image = Image.new("RGB", (100, 50), (60, 120, 55))
        result = app.preprocess_image(image)

        self.assertEqual(result.shape, (1, 224, 224, 3))
        self.assertEqual(result.dtype, np.float32)

        expected_array = np.asarray(
            image.resize((224, 224)), dtype=np.float32
        )
        expected = preprocess_input(
            np.expand_dims(expected_array, axis=0)
        )
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)

        # Keras ResNet50 preprocess_input swaps RGB -> BGR and subtracts
        # the ImageNet channel means [103.94, 116.78, 123.68] (B, G, R).
        np.testing.assert_allclose(
            result[0, 0, 0],
            np.array([55.0, 120.0, 60.0])
            - np.array([103.94, 116.78, 123.68], dtype=np.float32),
            atol=0.1,
        )

    def test_predict_image_argmax_confidence_and_class_order(self):
        for index, expected_class in enumerate(app.CLASS_NAMES):
            with self.subTest(index=index, expected=expected_class):
                probabilities = [0.1, 0.1, 0.1, 0.1]
                probabilities[index] = 0.7
                model = FakeModel(probabilities)
                image = Image.new("RGB", (32, 32), (60, 120, 55))

                predicted_class, confidence, probs = (
                    app.predict_image(model, image)
                )

                self.assertEqual(model.predict_calls, 1)
                self.assertEqual(predicted_class, expected_class)
                self.assertAlmostEqual(confidence, 0.7, places=6)
                self.assertEqual(len(probs), 4)
                self.assertEqual(int(np.argmax(probs)), index)
                np.testing.assert_allclose(
                    probs, np.array(probabilities, dtype=np.float32)
                )

    @unittest.skipUnless(
        DATASET_PATH is not None and DATASET_PATH.is_dir(),
        DATASET_SKIP_REASON,
    )
    def test_real_model_on_labeled_dataset_samples(self):
        """Verify empirical mapping against real labeled images (3/class)."""
        import keras

        st.cache_resource.clear()
        model = keras.models.load_model(
            app.MODEL_PATH, compile=False
        )
        checked = 0
        for folder_name, expected_index in DATASET_EXPECTED.items():
            images = sorted(
                (DATASET_PATH / folder_name).glob("*.jpg")
            )[:3]
            self.assertEqual(len(images), 3, folder_name)
            for path in images:
                with Image.open(path) as opened:
                    image = opened.convert("RGB")
                probabilities = app.predict_image(model, image)[2]
                self.assertEqual(
                    int(np.argmax(probabilities)),
                    expected_index,
                    f"{folder_name}/{path.name}",
                )
                checked += 1
        self.assertEqual(checked, 12)


class PredictionAppTests(AppTestCase):

    def test_app_shows_each_of_the_four_classes(self):
        content = make_png()
        file_hash = sha256_hex(content)
        for index, expected_class in enumerate(app.CLASS_NAMES):
            with self.subTest(index=index, expected=expected_class):
                st.cache_resource.clear()
                probs = [0.05, 0.05, 0.05, 0.05]
                probs[index] = 0.85
                fake = FakeModel(probs)
                with patch(
                    "keras.models.load_model", return_value=fake
                ):
                    at = AppTest.from_file(
                        APP_PATH, default_timeout=30
                    ).run()
                    at.file_uploader[0].set_value(
                        ("leaf.png", content, "image/png")
                    ).run()
                    self.assertEqual(len(at.exception), 0)
                    self.assertEqual(fake.predict_calls, 1)
                    label = app.CLASS_LABELS[expected_class]
                    self.assertIn(
                        label,
                        " ".join(m.value for m in at.markdown),
                    )
                    self.assertEqual(
                        at.session_state["prediction_history"][0][
                            "Hasil Prediksi"
                        ],
                        label,
                    )
                    self.assertEqual(
                        at.session_state["prediction_cache"][file_hash][0],
                        expected_class,
                    )


if __name__ == "__main__":
    unittest.main()
