
import streamlit as st
import keras
import numpy as np
import hashlib
import io
import math
import os
import requests
import tempfile
import time
import warnings

from pathlib import Path
from datetime import datetime
from PIL import Image, ImageFile, UnidentifiedImageError
from keras.applications.resnet50 import preprocess_input


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TomatoCare | AI Plant Detection",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CONFIGURATION
# =====================================================

# Path absolut relatif terhadap lokasi app.py agar tidak bergantung
# pada working directory saat dijalankan (lokal maupun deployment).
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "resnet50_tomato_clean_final.keras"
)

MODEL_RELEASE_URL = (
    "https://github.com/daffaiman/TomatoCare/"
    "releases/download/v2.0.0/resnet50_tomato_clean_final.keras"
)

# Identitas terverifikasi aset GitHub Release v2.0.0.
MODEL_EXPECTED_SIZE = 197878855
MODEL_SHA256 = (
    "bf901d88a6b5387b5078dff8c7d3508b4281c3dd667aebd244a925c156c8d1bf"
)

# Streaming 1 MiB per potongan dengan timeout (connect, read) agar
# pengunduhan ~189 MiB tidak membebani memori maupun menggantung selamanya.
MODEL_DOWNLOAD_CHUNK_SIZE = 1024 * 1024
MODEL_DOWNLOAD_TIMEOUT = (10, 60)
MODEL_DOWNLOAD_MAX_SECONDS = 600  # batas total agar unduhan tidak menggantung


class ModelProvisionError(Exception):
    """Error saat menyediakan, mengunduh, atau memvalidasi file model."""


# Batas unggahan dan decoded image untuk menghindari file rusak/
# berukuran berlebih yang membebani memori saat diproses.
MAX_UPLOAD_SIZE_MB = 10
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000  # ~5000 x 5000 piksel

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
ImageFile.LOAD_TRUNCATED_IMAGES = False

CLASS_NAMES = [
    "Tomato_healthy",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Bacterial_spot"
]

CLASS_LABELS = {
    "Tomato_healthy": "Healthy",
    "Tomato_Early_blight": "Early Blight",
    "Tomato_Late_blight": "Late Blight",
    "Tomato_Bacterial_spot": "Bacterial Spot"
}

CLASS_ICONS = {
    "Tomato_healthy": "🌿",
    "Tomato_Early_blight": "🍂",
    "Tomato_Late_blight": "🟤",
    "Tomato_Bacterial_spot": "🦠"
}

CLASS_DESCRIPTIONS = {
    "Tomato_healthy": (
        "Daun tomat teridentifikasi dalam kondisi sehat "
        "berdasarkan hasil klasifikasi model."
    ),
    "Tomato_Early_blight": (
        "Model mengidentifikasi karakteristik yang menyerupai "
        "penyakit Early Blight."
    ),
    "Tomato_Late_blight": (
        "Model mengidentifikasi karakteristik yang menyerupai "
        "penyakit Late Blight."
    ),
    "Tomato_Bacterial_spot": (
        "Model mengidentifikasi karakteristik yang menyerupai "
        "penyakit Bacterial Spot."
    )
}

DISEASE_INFO = {
    "Tomato_healthy": {
        "name": "Healthy",
        "cause": "Tidak ditemukan indikasi penyakit berdasarkan klasifikasi model.",
        "symptoms": (
            "Daun umumnya berwarna hijau dan tidak menunjukkan "
            "bercak atau kerusakan yang mencolok."
        ),
        "handling": (
            "Pertahankan penyiraman dan pemupukan yang seimbang. "
            "Lakukan pemantauan tanaman secara rutin."
        )
    },
    "Tomato_Early_blight": {
        "name": "Early Blight",
        "cause": "Umumnya disebabkan oleh jamur Alternaria solani.",
        "symptoms": (
            "Bercak cokelat pada daun, sering kali memiliki "
            "pola lingkaran konsentris dan dapat disertai "
            "daun menguning."
        ),
        "handling": (
            "Buang bagian tanaman yang terinfeksi, jaga sirkulasi "
            "udara, dan hindari penyiraman langsung pada daun."
        )
    },
    "Tomato_Late_blight": {
        "name": "Late Blight",
        "cause": (
            "Disebabkan oleh Phytophthora infestans, "
            "organisme golongan oomycete."
        ),
        "symptoms": (
            "Bercak gelap tidak beraturan pada daun yang dapat "
            "berkembang menjadi kerusakan jaringan."
        ),
        "handling": (
            "Pisahkan tanaman yang dicurigai terinfeksi, buang "
            "bagian yang rusak secara aman, dan kurangi kelembapan "
            "pada permukaan daun."
        )
    },
    "Tomato_Bacterial_spot": {
        "name": "Bacterial Spot",
        "cause": "Umumnya berkaitan dengan kelompok bakteri Xanthomonas.",
        "symptoms": (
            "Bercak kecil berwarna gelap pada daun dan terkadang "
            "disertai area menguning."
        ),
        "handling": (
            "Gunakan bibit sehat, jaga kebersihan peralatan, "
            "hindari percikan air antartanaman, dan buang bagian "
            "tanaman yang terinfeksi."
        )
    }
}


# =====================================================
# 3. SESSION STATE
# =====================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if (
    "processed_files" not in st.session_state
    or not isinstance(st.session_state.processed_files, set)
):
    st.session_state.processed_files = set()

# Cache prediksi per-sesi: hash SHA-256 gambar -> hasil prediksi.
if (
    "prediction_cache" not in st.session_state
    or not isinstance(st.session_state.prediction_cache, dict)
):
    st.session_state.prediction_cache = {}

# ID unggahan yang aktif saat riwayat terakhir dikosongkan.
# Dipakai agar rerun otomatis setelah "Hapus Riwayat" tidak langsung
# memasukkan kembali gambar yang sedang tampil, sedangkan unggahan
# eksplisit berikutnya (file_id baru) tetap bisa tercatat.
if "cleared_upload_file_id" not in st.session_state:
    st.session_state.cleared_upload_file_id = None


# =====================================================
# 4. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #f5f8f5;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #123b2a 0%,
        #1c5138 100%
    );
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Hero section */
.hero {
    background: linear-gradient(
        120deg,
        #174d34,
        #2d8050
    );
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 24px rgba(20, 70, 40, 0.12);
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
    font-weight: 800;
}

.hero p {
    color: #e2f2e7;
    font-size: 15px;
    margin-bottom: 0;
}

/* Section titles */
.section-title {
    font-size: 21px;
    font-weight: 800;
    color: #174b30;
    margin-bottom: 5px;
}

.section-description {
    color: #718176;
    font-size: 13px;
    margin-bottom: 18px;
}

/* Result */
.result-box {
    background: #edf7ef;
    border: 1px solid #cce5d2;
    border-radius: 16px;
    padding: 22px;
    margin-top: 12px;
    margin-bottom: 20px;
}

.result-caption {
    font-size: 11px;
    font-weight: 800;
    color: #578066;
    letter-spacing: 1.5px;
}

.result-name {
    font-size: 27px;
    font-weight: 800;
    color: #175b35;
    margin-top: 8px;
    margin-bottom: 8px;
}

.result-description {
    color: #496451;
    font-size: 13px;
    line-height: 1.7;
}

.confidence-label {
    color: #617568;
    font-size: 12px;
    font-weight: 700;
    margin-top: 15px;
}

.confidence-value {
    color: #17643b;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 8px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2ebe3;
    border-radius: 15px;
    padding: 17px;
    box-shadow: 0 3px 12px rgba(20, 50, 30, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #718176 !important;
}

[data-testid="stMetricValue"] {
    color: #175b35 !important;
}

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 17px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #f8fbf8;
    border: 1px dashed #9bbda3;
    border-radius: 14px;
    padding: 12px;
}

/* Disease information expander */
[data-testid="stExpander"] {
    background-color: #ffffff !important;
    border: 1px solid #dce9df !important;
    border-radius: 14px;
    margin-bottom: 10px;
}

[data-testid="stExpander"] summary {
    color: #174b30 !important;
    font-weight: 700 !important;
}

[data-testid="stExpander"] summary p {
    color: #174b30 !important;
}

[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {
    color: #405b49 !important;
    line-height: 1.7;
}

[data-testid="stExpander"] strong {
    color: #17643b !important;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
    font-weight: 700;
}

/* Footer */
.footer {
    text-align: center;
    color: #819187;
    font-size: 12px;
    padding: 25px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 5. MODEL PROVISIONING & LOADING
# =====================================================

def _sha256_file(path):
    """Hitung SHA-256 secara streaming agar penggunaan memori efisien."""

    digest = hashlib.sha256()

    with open(path, "rb") as file_obj:
        for chunk in iter(
            lambda: file_obj.read(MODEL_DOWNLOAD_CHUNK_SIZE), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _validate_model_file(path):
    """
    Periksa ukuran dan SHA-256 file model terhadap Release v2.0.0.

    Mengembalikan (is_valid, detail_error); detail_error None bila valid.
    """

    if not path.is_file():
        return False, f"File model tidak ditemukan: {path}"

    actual_size = path.stat().st_size
    if actual_size != MODEL_EXPECTED_SIZE:
        return (
            False,
            f"ukuran {actual_size} byte (diharapkan "
            f"{MODEL_EXPECTED_SIZE} byte)",
        )

    actual_hash = _sha256_file(path)
    if actual_hash != MODEL_SHA256:
        return (
            False,
            f"SHA-256 {actual_hash} (diharapkan {MODEL_SHA256})",
        )

    return True, None


def download_model():
    """
    Unduh model dari GitHub Release v2.0.0 secara streaming ke MODEL_PATH.

    Data ditulis ke berkas sementara pada folder yang sama, divalidasi
    ukuran dan SHA-256-nya, lalu dipindahkan secara atomik ke MODEL_PATH.
    Berkas yang tidak valid tidak pernah ditempatkan di MODEL_PATH.
    """

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None
    total_bytes = 0
    started_at = time.monotonic()

    try:
        with requests.get(
            MODEL_RELEASE_URL,
            stream=True,
            timeout=MODEL_DOWNLOAD_TIMEOUT,
        ) as response:
            response.raise_for_status()

            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared_size = int(content_length)
                except (TypeError, ValueError):
                    declared_size = None

                if (
                    declared_size is not None
                    and declared_size != MODEL_EXPECTED_SIZE
                ):
                    raise ModelProvisionError(
                        "Ukuran aset di server tidak sesuai dengan "
                        f"Release v2.0.0: {declared_size} byte "
                        f"(diharapkan {MODEL_EXPECTED_SIZE} byte)."
                    )

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=MODEL_PATH.parent,
                prefix=f".{MODEL_PATH.name}.",
                suffix=".part",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)

                for chunk in response.iter_content(
                    chunk_size=MODEL_DOWNLOAD_CHUNK_SIZE
                ):
                    if not chunk:
                        continue

                    if (
                        time.monotonic() - started_at
                        >= MODEL_DOWNLOAD_MAX_SECONDS
                    ):
                        raise ModelProvisionError(
                            "Unduhan melebihi batas waktu total "
                            f"({MODEL_DOWNLOAD_MAX_SECONDS} detik); "
                            "file tidak dimuat."
                        )

                    total_bytes += len(chunk)
                    if total_bytes > MODEL_EXPECTED_SIZE:
                        raise ModelProvisionError(
                            "Unduhan melebihi ukuran yang diharapkan "
                            f"({MODEL_EXPECTED_SIZE} byte); "
                            "file tidak dimuat."
                        )

                    temp_file.write(chunk)

        if total_bytes != MODEL_EXPECTED_SIZE:
            raise ModelProvisionError(
                "Unduhan terpotong: hanya diterima "
                f"{total_bytes} dari {MODEL_EXPECTED_SIZE} byte; "
                "file tidak dimuat."
            )

        is_valid, detail = _validate_model_file(temp_path)
        if not is_valid:
            raise ModelProvisionError(
                "Validasi SHA-256 gagal setelah pengunduhan "
                f"({detail}); file tidak dimuat."
            )

        # Jika sesi lain selesai mengunduh lebih dulu, gunakan hasilnya.
        if MODEL_PATH.is_file():
            existing_valid, _ = _validate_model_file(MODEL_PATH)
            if existing_valid:
                return

        os.replace(temp_path, MODEL_PATH)
        temp_path = None

    except ModelProvisionError:
        raise
    except requests.exceptions.RequestException as error:
        raise ModelProvisionError(
            "Gagal mengunduh model dari GitHub Release v2.0.0 "
            f"({error}). Periksa koneksi internet lalu coba lagi."
        ) from error
    except OSError as error:
        raise ModelProvisionError(
            "Gagal menyimpan file model ke "
            f"{MODEL_PATH.parent}: {error}. "
            "Periksa ruang disk dan izin penulisan."
        ) from error
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def ensure_model_file():
    """
    Pastikan model valid tersedia di MODEL_PATH.

    Pengunduhan otomatis hanya dilakukan bila file belum ada atau tidak
    lolos validasi ukuran/SHA-256. Setelah tersedia, pemanggilan berikutnya
    tidak mengunduh ulang.
    """

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.is_file():
        is_valid, detail = _validate_model_file(MODEL_PATH)
        if is_valid:
            return

        # Berkas lokal rusak: ganti hanya setelah unduhan baru tervalidasi.
        print(
            f"[TomatoCare] Model lokal tidak valid ({detail}); "
            "mengunduh ulang dari GitHub Release v2.0.0."
        )

    download_model()


@st.cache_resource
def load_model():

    ensure_model_file()

    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# =====================================================
# 5B. IMAGE UPLOAD VALIDATION
# =====================================================

def load_valid_image(file_bytes):
    """
    Validasi ukuran, decode penuh, dan konversi gambar ke RGB.

    Mengembalikan (image, error_message); salah satu bernilai None.
    """

    if not file_bytes:
        return None, "File gambar kosong."

    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        return (
            None,
            f"Ukuran gambar melebihi batas {MAX_UPLOAD_SIZE_MB} MB."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(file_bytes)) as opened:
                # Paksa decoding seluruh piksel agar file terpotong/
                # rusak terdeteksi sebelum masuk ke pipeline prediksi.
                opened.load()

                # convert() menghasilkan objek baru yang aman dipakai
                # setelah file sumber ditutup.
                image = opened.convert("RGB")

        return image, None

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError,
    ) as error:
        return None, f"Gambar tidak valid atau rusak: {error}"


# =====================================================
# 6. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    image_array = preprocess_input(image_array)

    return image_array


# =====================================================
# 7. IMAGE PREDICTION
# =====================================================

def predict_image(model, image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    probabilities = predictions[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    return (
        predicted_class,
        confidence,
        probabilities
    )


def is_valid_prediction(result):
    """Periksa apakah entri cache berformat hasil prediksi yang valid."""

    if not (
        isinstance(result, tuple)
        and len(result) == 3
        and result[0] in CLASS_NAMES
    ):
        return False

    confidence, probabilities = result[1], result[2]

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0.0 <= confidence <= 1.0
    ):
        return False

    if not isinstance(probabilities, list):
        return False

    if len(probabilities) != len(CLASS_NAMES):
        return False

    return all(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
        for value in probabilities
    )


# =====================================================
# 8. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 5px 25px;">
        <div style="font-size:55px;">🍅</div>
        <div style="
            font-size:25px;
            font-weight:900;
            letter-spacing:1px;
        ">
            TomatoCare
        </div>
        <div style="
            font-size:11px;
            color:#d1e8d7;
            margin-top:5px;
        ">
            AI Plant Disease Detection
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🧭 Navigation")
    st.markdown("""
    - 🏠 Dashboard
    - 🔬 Disease Detection
    - 📊 Prediction History
    - 📚 Disease Information
    """)

    st.divider()

    st.markdown("### ℹ️ About TomatoCare")

    st.markdown("""
    TomatoCare merupakan prototipe klasifikasi
    penyakit daun tomat menggunakan pendekatan
    Deep Learning dengan arsitektur ResNet50.
    """)

    st.markdown("### 🧠 Model Information")

    st.markdown("""
    - **Architecture:** ResNet50
    - **Input:** 224 × 224 pixels
    - **Classes:** 4 categories
    - **Framework:** TensorFlow / Keras
    """)

    st.divider()

    st.caption(
        "TomatoCare Project | Data Science"
    )


# =====================================================
# 9. HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">
    <h1>🍅 TomatoCare Dashboard</h1>
    <p>
        Sistem klasifikasi penyakit daun tomat berbasis
        Artificial Intelligence untuk mendukung proses
        identifikasi awal pada sektor Agritech.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 10. DASHBOARD METRICS
# =====================================================

total_predictions = len(
    st.session_state.prediction_history
)

st.markdown(
    '<div class="section-title">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Ringkasan aktivitas klasifikasi TomatoCare.'
    '</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric(
        "Total Prediksi",
        total_predictions,
        help="Jumlah gambar yang tercatat dalam riwayat."
    )

with metric2:
    st.metric(
        "Jumlah Kelas",
        len(CLASS_NAMES)
    )

with metric3:
    st.metric(
        "Arsitektur Model",
        "ResNet50"
    )


st.write("")


# =====================================================
# 11. IMAGE UPLOAD AND RESULT SECTION
# =====================================================

left_col, right_col = st.columns(
    [1, 1],
    gap="large"
)

uploaded_file = None
image = None

# -------------------------
# IMAGE UPLOAD
# -------------------------

with left_col:

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">📤 Disease Detection</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'Unggah gambar daun tomat untuk memulai klasifikasi.'
            '</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Pilih gambar daun tomat",
            type=["jpg", "jpeg", "png"],
            max_upload_size=MAX_UPLOAD_SIZE_MB,
            help=(
                "Gunakan gambar daun tomat yang jelas "
                f"(maks. {MAX_UPLOAD_SIZE_MB} MB)."
            )
        )

        image = None
        upload_error = None

        if uploaded_file is not None:

            file_bytes = uploaded_file.getvalue()

            image, upload_error = load_valid_image(file_bytes)

            if upload_error is not None:

                st.error(upload_error)

                st.caption(
                    "Silakan unggah file JPG, JPEG, atau PNG "
                    "yang valid dan tidak rusak."
                )

            else:

                st.image(
                    image,
                    caption="Gambar yang diunggah",
                    width="stretch"
                )

                st.success(
                    f"Gambar berhasil dimuat: {uploaded_file.name}"
                )

        else:

            st.info(
                "Silakan unggah gambar daun tomat "
                "dengan format JPG, JPEG, atau PNG."
            )


# -------------------------
# RESULT
# -------------------------

with right_col:

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">🔬 Detection Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'Hasil analisis berdasarkan prediksi model ResNet50.'
            '</div>',
            unsafe_allow_html=True
        )

        if image is None:

            if upload_error is not None:

                st.error(
                    "Prediksi dibatalkan karena gambar tidak valid."
                )

            else:

                st.info(
                    "Hasil klasifikasi akan ditampilkan di sini "
                    "setelah gambar diunggah."
                )

            st.markdown("""
            <div style="
                text-align:center;
                padding:45px 10px;
                color:#a1afa5;
            ">
                <div style="font-size:48px;">🔎</div>
                <div style="font-size:14px;">
                    Menunggu gambar untuk dianalisis
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            try:

                # Hitung identitas gambar lebih dulu agar hasil
                # prediksi bisa diambil dari cache tanpa inferensi ulang.
                file_hash = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()

                cached_result = (
                    st.session_state.prediction_cache.get(file_hash)
                )

                if is_valid_prediction(cached_result):

                    # Cache hit: pakai hasil sebelumnya tanpa inferensi.
                    (
                        predicted_class,
                        confidence,
                        probabilities,
                    ) = cached_result

                else:

                    with st.spinner(
                        "AI sedang menganalisis gambar..."
                    ):

                        model = load_model()

                        (
                            predicted_class,
                            confidence,
                            probabilities,
                        ) = predict_image(model, image)

                    # Simpan hanya nilai primitif agar aman di
                    # session_state dan tidak menyimpan objek PIL/model.
                    st.session_state.prediction_cache[file_hash] = (
                        predicted_class,
                        confidence,
                        [float(value) for value in probabilities]
                    )

                # Simpan riwayat hanya jika gambar belum tercatat pada
                # sesi ini dan bukan unggahan yang aktif saat riwayat
                # terakhir dikosongkan.
                upload_was_cleared = (
                    st.session_state.cleared_upload_file_id is not None
                    and getattr(uploaded_file, "file_id", None)
                    == st.session_state.cleared_upload_file_id
                )

                if (
                    file_hash not in st.session_state.processed_files
                    and not upload_was_cleared
                ):

                    history_entry = {
                        "Waktu": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        ),
                        "Nama Gambar": uploaded_file.name,
                        "Hasil Prediksi": CLASS_LABELS[predicted_class],
                        "Confidence": f"{confidence * 100:.2f}%"
                    }

                    st.session_state.prediction_history.append(
                        history_entry
                    )

                    st.session_state.processed_files.add(
                        file_hash
                    )

                # Result information
                label = CLASS_LABELS[predicted_class]
                icon = CLASS_ICONS[predicted_class]

                st.markdown(f"""
                <div class="result-box">
                    <div class="result-caption">
                        HASIL IDENTIFIKASI
                    </div>
                    <div class="result-name">
                        {icon} {label}
                    </div>
                    <div class="result-description">
                        {CLASS_DESCRIPTIONS[predicted_class]}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Confidence
                st.markdown(
                    '<div class="confidence-label">'
                    'MODEL CONFIDENCE'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="confidence-value">'
                    f'{confidence * 100:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.progress(
                    confidence
                )

                # Probability chart
                st.write("")

                st.markdown(
                    "**📊 Probabilitas Setiap Kelas**"
                )

                chart_data = {
                    CLASS_LABELS[class_name]: float(
                        probabilities[index]
                    )
                    for index, class_name in enumerate(CLASS_NAMES)
                }

                st.bar_chart(
                    chart_data,
                    horizontal=True
                )

                st.caption(
                    "Nilai probabilitas merupakan keluaran model "
                    "dan bukan jaminan diagnosis penyakit."
                )

            except ModelProvisionError as error:

                st.error(
                    "Model gagal disiapkan. Prediksi belum dapat "
                    f"dijalankan: {error}"
                )

                st.markdown(
                    f"Aplikasi mengunduh `{MODEL_PATH.name}` otomatis "
                    "dari [GitHub Release v2.0.0]"
                    f"({MODEL_RELEASE_URL}) ke `{MODEL_PATH.parent}`. "
                    "Pastikan koneksi internet tersedia, atau ikuti "
                    "panduan manual di `MODEL_SETUP.md`."
                )

            except FileNotFoundError:

                st.error(
                    "File model tidak ditemukan. Prediksi belum dapat "
                    "dijalankan."
                )

                st.markdown(
                    f"Letakkan file `{MODEL_PATH.name}` di "
                    f"`{MODEL_PATH.parent}` atau unduh dari "
                    "[GitHub Release v2.0.0]"
                    f"({MODEL_RELEASE_URL}). "
                    "Lihat `MODEL_SETUP.md` untuk panduan lengkap."
                )

            except Exception as error:

                st.error(
                    f"Gagal melakukan klasifikasi: {error}"
                )


# =====================================================
# 12. DISEASE INFORMATION SECTION
# =====================================================

st.write("")
st.divider()

st.markdown(
    '<div class="section-title">📚 Disease Information Center</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Informasi singkat mengenai empat kategori klasifikasi '
    'penyakit daun tomat.'
    '</div>',
    unsafe_allow_html=True
)

for class_name in CLASS_NAMES:

    disease = DISEASE_INFO[class_name]

    icon = CLASS_ICONS[class_name]

    with st.expander(
        f"{icon} {disease['name']}"
    ):

        st.markdown(
            f"**Penyebab / Keterangan**  \n"
            f"{disease['cause']}"
        )

        st.markdown(
            f"**Gejala Umum**  \n"
            f"{disease['symptoms']}"
        )

        st.markdown(
            f"**Penanganan Umum**  \n"
            f"{disease['handling']}"
        )


# =====================================================
# 13. PREDICTION HISTORY SECTION
# =====================================================

st.write("")
st.divider()

st.markdown(
    '<div class="section-title">📊 Prediction History</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Daftar gambar yang pernah dianalisis selama sesi aplikasi.'
    '</div>',
    unsafe_allow_html=True
)

history = st.session_state.prediction_history

if history:

    history_col1, history_col2 = st.columns(
        [3, 1]
    )

    with history_col1:

        st.metric(
            "Total Riwayat Prediksi",
            len(history)
        )

    with history_col2:

        st.write("")

        if st.button(
            "🗑️ Hapus Riwayat",
            key="clear_history",
            use_container_width=True
        ):

            # Reset state deduplikasi agar gambar yang sama dapat
            # dicatat lagi bila diunggah ulang secara eksplisit.
            st.session_state.processed_files = set()

            # Tandai unggahan yang sedang aktif supaya rerun otomatis
            # setelah penghapusan tidak menambahkannya kembali.
            # prediction_cache sengaja dipertahankan agar rerun dan
            # unggahan ulang tidak memicu inferensi model lagi.
            st.session_state.cleared_upload_file_id = (
                getattr(uploaded_file, "file_id", None)
                if uploaded_file is not None
                else None
            )

            st.session_state.prediction_history = []

            st.rerun()

    st.dataframe(
        history,
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "Belum ada riwayat prediksi. "
        "Unggah gambar daun tomat untuk memulai."
    )


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <b>🍅 TomatoCare</b><br>
    AI-Based Tomato Leaf Disease Classification<br>
    <span>
        Prototype for Early Identification in Agritech
    </span>
</div>
""", unsafe_allow_html=True)
