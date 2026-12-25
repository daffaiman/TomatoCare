"""Shared helpers for TomatoCare tests (no external test dependencies)."""

import hashlib
import io
import os
import struct
import sys
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(ROOT / "app.py")
MODEL_PATH = ROOT / "models" / "resnet50_tomato_clean_final.keras"
# Lokasi dataset PlantVillage untuk pengujian model asli dapat
# dikonfigurasi lewat environment variable, tanpa path absolut tetap.
DATASET_DIR_ENV = "TOMATOCARE_DATASET_DIR"
_dataset_dir = os.environ.get(DATASET_DIR_ENV)
DATASET_PATH = (
    Path(_dataset_dir).expanduser() if _dataset_dir else None
)
DATASET_SKIP_REASON = (
    f"Dataset PlantVillage tidak tersedia; atur variabel lingkungan "
    f"{DATASET_DIR_ENV} ke direktori dataset untuk menjalankan "
    "pengujian model asli."
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_png(size=(32, 32), mode="RGB", color=None):
    if color is None:
        color = (
            80 if mode == "L"
            else (60, 120, 55, 255) if mode == "RGBA"
            else (60, 120, 55)
        )
    buffer = io.BytesIO()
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


def make_oversized_bytes(max_mb=10):
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00" * (max_mb * 1024 * 1024 + 1)
    )


def make_decompression_bomb_png(width=6000, height=6000):
    """Small PNG whose header declares a pixel count above the limit."""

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


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


class FakeModel:
    """Counts inference calls and verifies the ResNet50 input tensor."""

    def __init__(self, probabilities=None):
        self.predict_calls = 0
        self.probabilities = np.array(
            probabilities if probabilities is not None
            else [0.05, 0.15, 0.70, 0.10],
            dtype=np.float32,
        )

    def predict(self, processed_image, verbose=0):
        self.predict_calls += 1
        assert processed_image.shape == (1, 224, 224, 3)
        assert processed_image.dtype == np.float32
        return np.expand_dims(self.probabilities, axis=0)


class AppTestCase(unittest.TestCase):
    """Base class for AppTest suites using a counting fake model."""

    probabilities = None

    def setUp(self):
        st.cache_resource.clear()
        self.fake_model = FakeModel(self.probabilities)
        patcher = patch(
            "keras.models.load_model", return_value=self.fake_model
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertFalse(self.at.exception)

    def upload(self, filename, content, at=None):
        """Explicit file selection (fresh upload file_id)."""
        target = self.at if at is None else at
        target.file_uploader[0].set_value(
            (filename, content, "image/png")
        ).run()
        self.assertFalse(target.exception)
        return target

    def clear_history(self):
        self.at.button(key="clear_history").click().run()
        self.assertFalse(self.at.exception)

    def assert_no_app_exception(self, at=None):
        target = self.at if at is None else at
        self.assertEqual(len(target.exception), 0)
