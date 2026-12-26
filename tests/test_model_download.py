"""E. Model provisioning tests: local cache, streaming download, integrity."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
from helpers import APP_PATH, AppTestCase, FakeModel, make_png, sha256_hex

PAYLOAD = b"fake-keras-model-content-for-provisioning-tests" * 20


class FakeResponse:
    """Minimal requests.Response stand-in supporting streaming iteration."""

    def __init__(
        self,
        payload=PAYLOAD,
        status_code=200,
        content_length=None,
        chunk_error=None,
    ):
        self.payload = payload
        self.status_code = status_code
        self.headers = (
            {} if content_length is None
            else {"Content-Length": str(content_length)}
        )
        self.chunk_error = chunk_error
        self.raise_for_status_calls = 0
        self.iter_content_calls = 0
        self.entered = False
        self.exited = False

    def raise_for_status(self):
        self.raise_for_status_calls += 1
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(
                f"HTTP {self.status_code}"
            )

    def iter_content(self, chunk_size):
        self.iter_content_calls += 1
        assert chunk_size > 0
        for offset in range(0, len(self.payload), chunk_size):
            if self.chunk_error is not None:
                raise self.chunk_error
            yield self.payload[offset : offset + chunk_size]

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *args):
        self.exited = True
        return False


class ModelProvisioningTests(unittest.TestCase):
    """Unit tests for ensure_model_file, download_model and load_model."""

    def setUp(self):
        st.cache_resource.clear()
        self.tmp_root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.fake_model = FakeModel()
        self.model_patcher = patch(
            "keras.models.load_model", return_value=self.fake_model
        )
        self.mock_load = self.startPatcher(self.model_patcher)

    def tearDown(self):
        st.cache_resource.clear()

    def startPatcher(self, patcher):
        mock = patcher.start()
        self.addCleanup(patcher.stop)
        return mock

    def use_temp_model_path(self, payload=PAYLOAD, expected_hash=None):
        model_path = self.tmp_root / "models" / "resnet50_tomato_clean_final.keras"
        patcher = patch.multiple(
            app,
            MODEL_PATH=model_path,
            MODEL_EXPECTED_SIZE=len(payload),
            MODEL_SHA256=(
                sha256_hex(payload)
                if expected_hash is None else expected_hash
            ),
        )
        self.startPatcher(patcher)
        return model_path

    def assert_no_part_files(self, folder):
        self.assertFalse(
            list(folder.glob("*.part")) + list(folder.glob(".*.part")),
            "Berkas sementara harus dibersihkan",
        )

    def test_release_constants_match_verified_v2(self):
        self.assertEqual(app.MODEL_EXPECTED_SIZE, 197878855)
        self.assertEqual(
            app.MODEL_SHA256,
            "bf901d88a6b5387b5078dff8c7d3508b4281c3dd667aebd244a925c156c8d1bf",
        )
        self.assertGreater(app.MODEL_DOWNLOAD_CHUNK_SIZE, 0)
        self.assertLessEqual(app.MODEL_DOWNLOAD_CHUNK_SIZE, 4 * 1024 * 1024)
        self.assertEqual(len(app.MODEL_DOWNLOAD_TIMEOUT), 2)
        self.assertTrue(all(t > 0 for t in app.MODEL_DOWNLOAD_TIMEOUT))
        self.assertGreater(app.MODEL_DOWNLOAD_MAX_SECONDS, 0)

    def test_local_valid_model_skips_download_and_is_cached(self):
        model_path = self.use_temp_model_path()
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(PAYLOAD)

        with patch("requests.get", side_effect=AssertionError(
            "Tidak boleh mengunduh saat model lokal valid"
        )):
            first = app.load_model()
            st.cache_resource.clear()
            second = app.load_model()

        self.assertIs(first, self.fake_model)
        self.assertIs(second, self.fake_model)
        self.assertEqual(self.mock_load.call_count, 2)
        self.mock_load.assert_called_with(model_path, compile=False)

    def test_missing_model_downloads_streams_and_validates(self):
        model_path = self.use_temp_model_path()
        self.assertFalse(model_path.parent.exists())

        response = FakeResponse(content_length=len(PAYLOAD))
        with patch("requests.get", return_value=response) as mock_get:
            result = app.load_model()
            st.cache_resource.clear()
            second = app.load_model()

        self.assertIs(result, self.fake_model)
        self.assertIs(second, self.fake_model)
        self.assertEqual(mock_get.call_count, 1)
        mock_get.assert_called_once_with(
            app.MODEL_RELEASE_URL,
            stream=True,
            timeout=app.MODEL_DOWNLOAD_TIMEOUT,
        )
        self.assertEqual(response.raise_for_status_calls, 1)
        self.assertEqual(response.iter_content_calls, 1)
        self.assertTrue(response.entered and response.exited)
        self.assertTrue(model_path.is_file())
        self.assertEqual(model_path.read_bytes(), PAYLOAD)
        self.assertEqual(
            hashlib.sha256(model_path.read_bytes()).hexdigest(),
            app.MODEL_SHA256,
        )
        self.mock_load.assert_called_with(model_path, compile=False)
        self.assert_no_part_files(model_path.parent)

    def test_checksum_mismatch_is_rejected_and_model_not_loaded(self):
        bad_hash = "0" * 64
        model_path = self.use_temp_model_path(expected_hash=bad_hash)
        response = FakeResponse(content_length=len(PAYLOAD))

        with patch("requests.get", return_value=response):
            with self.assertRaises(app.ModelProvisionError) as ctx:
                app.load_model()

        self.assertIn("SHA-256", str(ctx.exception))
        self.assertFalse(model_path.exists())
        self.assertEqual(self.mock_load.call_count, 0)
        self.assertTrue(response.exited)
        self.assert_no_part_files(model_path.parent)

    def test_declared_size_mismatch_is_rejected_before_writing(self):
        model_path = self.use_temp_model_path()
        response = FakeResponse(content_length=len(PAYLOAD) + 1)

        with patch("requests.get", return_value=response):
            with self.assertRaises(app.ModelProvisionError) as ctx:
                app.load_model()

        self.assertIn("Ukuran aset", str(ctx.exception))
        self.assertEqual(response.iter_content_calls, 0)
        self.assertFalse(model_path.exists())
        self.assertEqual(self.mock_load.call_count, 0)
        self.assert_no_part_files(model_path.parent)

    def test_truncated_download_is_rejected(self):
        model_path = self.use_temp_model_path()
        response = FakeResponse(
            payload=PAYLOAD[: len(PAYLOAD) // 2],
            content_length=len(PAYLOAD),
        )

        with patch("requests.get", return_value=response):
            with self.assertRaises(app.ModelProvisionError) as ctx:
                app.load_model()

        self.assertIn("terpotong", str(ctx.exception))
        self.assertFalse(model_path.exists())
        self.assertEqual(self.mock_load.call_count, 0)
        self.assert_no_part_files(model_path.parent)

    def test_oversized_download_is_rejected(self):
        model_path = self.use_temp_model_path()
        response = FakeResponse(payload=PAYLOAD + b"extra")

        with patch("requests.get", return_value=response):
            with self.assertRaises(app.ModelProvisionError) as ctx:
                app.load_model()

        self.assertIn("melebihi ukuran", str(ctx.exception))
        self.assertFalse(model_path.exists())
        self.assertEqual(self.mock_load.call_count, 0)
        self.assert_no_part_files(model_path.parent)

    def test_network_and_http_errors_are_reported_clearly(self):
        model_path = self.use_temp_model_path()
        errors = [
            requests.exceptions.ConnectionError("DNS gagal"),
            requests.exceptions.Timeout("batas waktu habis"),
            FakeResponse(status_code=503, content_length=len(PAYLOAD)),
            FakeResponse(chunk_error=requests.exceptions.ChunkedEncodingError(
                "koneksi terputus saat streaming"
            ), content_length=len(PAYLOAD)),
        ]

        for error in errors:
            with self.subTest(error=type(error).__name__):
                st.cache_resource.clear()
                mock_get = (
                    patch("requests.get", side_effect=error)
                    if isinstance(error, Exception)
                    else patch("requests.get", return_value=error)
                )
                with mock_get:
                    with self.assertRaises(app.ModelProvisionError) as ctx:
                        app.load_model()

                self.assertIn("Gagal", str(ctx.exception))
                self.assertFalse(model_path.exists())
                self.assertEqual(self.mock_load.call_count, 0)
                self.assert_no_part_files(model_path.parent)

    def test_total_download_time_budget_is_enforced(self):
        model_path = self.use_temp_model_path()
        patcher = patch.object(app, "MODEL_DOWNLOAD_MAX_SECONDS", 0)
        self.startPatcher(patcher)

        with patch("requests.get", return_value=FakeResponse(
            content_length=len(PAYLOAD)
        )):
            with self.assertRaises(app.ModelProvisionError) as ctx:
                app.load_model()

        self.assertIn("batas waktu total", str(ctx.exception))
        self.assertFalse(model_path.exists())
        self.assertEqual(self.mock_load.call_count, 0)
        self.assert_no_part_files(model_path.parent)

    def test_invalid_local_model_is_replaced_by_verified_download(self):
        model_path = self.use_temp_model_path()
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"corrupted-local-model")

        with patch("requests.get", return_value=FakeResponse(
            content_length=len(PAYLOAD)
        )) as mock_get:
            result = app.load_model()

        self.assertIs(result, self.fake_model)
        self.assertEqual(mock_get.call_count, 1)
        self.assertEqual(model_path.read_bytes(), PAYLOAD)
        self.mock_load.assert_called_with(model_path, compile=False)
        self.assert_no_part_files(model_path.parent)


class ModelProvisioningAppTests(AppTestCase):
    """UI tests for failed automatic download on Streamlit AppTest."""

    def test_download_failure_shows_clear_error_without_crash(self):
        source = Path(APP_PATH).read_text(encoding="utf-8")
        tmp_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        replacement = (
            "Path(r\""
            + str(tmp_dir)
            + "\")\n    / \"models\""
        )
        self.assertIn(
            'Path(__file__).resolve().parent\n    / "models"',
            source,
        )
        source = source.replace(
            'Path(__file__).resolve().parent\n    / "models"',
            replacement,
            1,
        )

        st.cache_resource.clear()
        with patch(
            "requests.get",
            side_effect=requests.exceptions.ConnectionError(
                "koneksi internet tidak tersedia"
            ),
        ):
            at = AppTest.from_string(source, default_timeout=30).run()
            at.file_uploader[0].set_value(
                ("leaf.png", make_png(), "image/png")
            ).run()

        self.assertEqual(len(at.exception), 0)
        errors = [e.value for e in at.error]
        self.assertTrue(
            any("Model gagal disiapkan" in e for e in errors),
            errors,
        )
        self.assertTrue(
            any("koneksi internet tidak tersedia" in e for e in errors),
            errors,
        )
        guidance = " ".join(m.value for m in at.markdown)
        self.assertIn("GitHub Release v2.0.0", guidance)
        self.assertIn("MODEL_SETUP.md", guidance)
        self.assertEqual(len(at.session_state["prediction_cache"]), 0)
        self.assertEqual(len(at.session_state["prediction_history"]), 0)


if __name__ == "__main__":
    unittest.main()
