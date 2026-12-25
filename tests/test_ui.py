"""F/G. Interface elements, error display, and end-to-end regression."""

import importlib
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from helpers import (
    APP_PATH,
    AppTestCase,
    make_corrupted_bytes,
    make_png,
    sha256_hex,
)

app = importlib.import_module("app")


class InterfaceAndRegressionTests(AppTestCase):

    def test_initial_dashboard_sidebar_and_information_ui(self):
        at = self.at
        self.assert_no_app_exception()

        # Dashboard metrics
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics["Total Prediksi"], "0")
        self.assertEqual(metrics["Jumlah Kelas"], "4")
        self.assertEqual(metrics["Arsitektur Model"], "ResNet50")

        # Hero, CSS, and footer (stored in markdown elements with HTML)
        html = " ".join(element.value for element in at.markdown)
        self.assertIn("TomatoCare Dashboard", html)
        self.assertIn('[data-testid="stSidebar"]', html)
        self.assertIn(".block-container", html)
        self.assertIn("AI-Based Tomato Leaf Disease Classification", html)

        # Sidebar sections / navigation and model info
        sidebar_text = " ".join(
            m.value for m in at.sidebar.markdown
        )
        for text in (
            "Navigation",
            "Dashboard",
            "Disease Detection",
            "Prediction History",
            "Disease Information",
            "Model Information",
            "ResNet50",
            "224 × 224",
        ):
            with self.subTest(sidebar=text):
                self.assertIn(text, sidebar_text)

        # Uploader settings
        uploader = at.file_uploader[0]
        self.assertEqual(uploader.max_upload_size_mb, 10)
        self.assertEqual(
            uploader.allowed_type, [".jpg", ".jpeg", ".png"]
        )
        self.assertIn("10 MB", uploader.help)

        # Four disease information expanders
        self.assertEqual(
            [e.label for e in at.expander],
            [
                "🌿 Healthy",
                "🍂 Early Blight",
                "🟤 Late Blight",
                "🦠 Bacterial Spot",
            ],
        )

        # Waiting / empty-history messages
        info_text = " ".join(i.value for i in at.info)
        self.assertIn("Silakan unggah gambar daun tomat", info_text)
        self.assertIn("Hasil klasifikasi akan ditampilkan di sini", info_text)
        self.assertIn("Belum ada riwayat prediksi", info_text)

        # No result elements before upload
        self.assertEqual(len(at.dataframe), 0)
        self.assertEqual(len(at.button), 0)
        self.assertEqual(len(at.progress), 0)

    def test_result_probability_section_history_and_clear_button(self):
        content = make_png()
        self.upload("leaf.png", content)

        self.assertEqual(len(self.at.error), 0)
        self.assertEqual(len(self.at.success), 1)
        self.assertIn(
            "Gambar berhasil dimuat: leaf.png",
            self.at.success[0].value,
        )
        self.assertEqual(len(self.at.image), 1)

        markdown = " ".join(m.value for m in self.at.markdown)
        self.assertIn("HASIL IDENTIFIKASI", markdown)
        self.assertIn("Late Blight", markdown)
        self.assertIn("MODEL CONFIDENCE", markdown)
        self.assertIn("Probabilitas Setiap Kelas", markdown)
        self.assertIn(
            "bukan jaminan diagnosis penyakit",
            " ".join(c.value for c in self.at.caption),
        )
        self.assertEqual(len(self.at.progress), 1)
        # Streamlit stores progress as an integer percentage.
        self.assertIn(self.at.progress[0].value, (69, 70))

        # History table + clear button + metric
        self.assertEqual(len(self.at.dataframe), 1)
        self.assertEqual(
            self.at.dataframe[0].value.to_dict("records")[0]["Hasil Prediksi"],
            "Late Blight",
        )
        self.assertEqual(
            [
                m.value
                for m in self.at.metric
                if m.label == "Total Riwayat Prediksi"
            ],
            ["1"],
        )
        self.assertEqual(
            [(b.label, b.key) for b in self.at.button],
            [("🗑️ Hapus Riwayat", "clear_history")],
        )

        self.clear_history()
        self.assertEqual(
            [m.value for m in self.at.metric if m.label == "Total Prediksi"],
            ["0"],
        )
        self.assertEqual(len(self.at.dataframe), 0)

    def test_invalid_upload_shows_error_without_crash(self):
        self.upload("broken.png", make_corrupted_bytes())

        self.assert_no_app_exception()
        errors = [e.value for e in self.at.error]
        self.assertTrue(
            any("Gambar tidak valid atau rusak" in e for e in errors),
            errors,
        )
        self.assertIn(
            "Prediksi dibatalkan karena gambar tidak valid.", errors
        )
        self.assertIn(
            "Silakan unggah file JPG, JPEG, atau PNG",
            " ".join(c.value for c in self.at.caption),
        )
        self.assertEqual(len(self.at.success), 0)
        self.assertEqual(len(self.at.image), 0)
        self.assertEqual(len(self.at.progress), 0)
        self.assertEqual(len(self.at.dataframe), 0)
        self.assertEqual(self.fake_model.predict_calls, 0)

    def test_missing_model_shows_friendly_guidance(self):
        st.cache_resource.clear()
        with patch(
            "keras.models.load_model",
            side_effect=FileNotFoundError(
                "File model tidak ditemukan: models/resnet50_tomato_clean_final.keras"
            ),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            at.file_uploader[0].set_value(
                ("leaf.png", make_png(), "image/png")
            ).run()

        self.assertEqual(len(at.exception), 0)
        errors = [e.value for e in at.error]
        self.assertIn(
            "File model tidak ditemukan. Prediksi belum dapat dijalankan.",
            errors,
        )
        guidance = " ".join(m.value for m in at.markdown)
        self.assertIn("GitHub Release v2.0.0", guidance)
        self.assertIn("MODEL_SETUP.md", guidance)
        self.assertIn("resnet50_tomato_clean_final.keras", guidance)
        self.assertEqual(
            len(at.session_state["prediction_cache"]), 0
        )

    def test_full_workflow_regression(self):
        content = make_png()
        file_hash = sha256_hex(content)

        # 1. Valid upload + rerun
        self.upload("leaf.png", content)
        self.at.run()
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )

        # 2. Invalid upload does not break state
        self.upload("broken.png", make_corrupted_bytes())
        self.assert_no_app_exception()
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )

        # 3. Explicit re-upload of the same valid image hits cache
        self.upload("leaf.png", content)
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )

        # 4. Clear history + rerun
        self.clear_history()
        self.at.run()
        self.assertEqual(
            self.at.session_state["processed_files"], set()
        )
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 0
        )
        self.assertIn(
            file_hash, self.at.session_state["prediction_cache"]
        )

        # 5. Re-upload same image records it again from cache
        self.upload("leaf.png", content)
        self.assertEqual(self.fake_model.predict_calls, 1)
        self.assertEqual(
            len(self.at.session_state["prediction_history"]), 1
        )
        self.assert_no_app_exception()


if __name__ == "__main__":
    unittest.main()
