# 🍅 TomatoCare AI

Aplikasi web klasifikasi citra daun tomat berbasis **Python**, **Streamlit**, dan **ResNet50** untuk membantu identifikasi awal kondisi daun tomat (sehat / penyakit) pada sektor Agritech.

> **Catatan:** TomatoCare adalah prototipe identifikasi awal berbasis model Deep Learning, bukan alat diagnosis agronomi atau medis yang tervalidasi secara klinis.

---

## 1. Latar Belakang dan Tujuan

Identifikasi penyakit daun tomat secara manual memerlukan pengalaman dan dapat terlambat mendeteksi gejala awal. TomatoCare menyediakan antarmuka web sederhana untuk mengunggah foto daun tomat, menjalankan model klasifikasi ResNet50, menampilkan kelas beserta tingkat keyakinan (*confidence*), serta menyimpan riwayat prediksi selama sesi aplikasi.

Tujuan proyek ini:

- Mendukung deteksi awal empat kondisi daun tomat dari citra.
- Menyajikan hasil prediksi beserta informasi gejala dan penanganan umum.
- Menjadi prototipe aplikasi AI yang dapat dijalankan secara lokal maupun disiapkan untuk deployment.

---

## 2. Teknologi dan Versi

Versi berikut adalah versi yang terpasang dan telah diuji pada lingkungan proyek (Python **3.11.9**):

| Library | Versi | Kegunaan |
| --- | --- | --- |
| Python | 3.11.9 | Runtime |
| Streamlit | 1.68.0 | Antarmuka web |
| TensorFlow | 2.22.0 | Backend Deep Learning |
| Keras | 3.15.1 | Memuat dan menjalankan model `.keras` |
| NumPy | 2.4.6 | Array dan preprocessing numerik |
| Pillow | 11.3.0 | Decode, validasi, dan konversi gambar |
| requests | 2.34.2 | Unduh otomatis model dari GitHub Release v2.0.0 |

Dependensi dideklarasikan pada `requirements.txt` dengan pin versi eksak. Pengujian menggunakan `unittest` bawaan Python tanpa dependensi tambahan.

---

## 3. Model ResNet50

File model: `models/resnet50_tomato_clean_final.keras` (**197.878.855 byte / ~189 MiB**, tidak disimpan di Git ? lihat `MODEL_SETUP.md`).

Spesifikasi yang terverifikasi dari arsitektur file `.keras`:

- **Backbone:** ResNet50 (179 layer; diawali `conv1_pad`, `conv1_conv`, …, `conv5_block3_out`).
- **Input:** `(None, 224, 224, 3)` — gambar RGB di-*resize* ke **224 × 224 piksel**.
- **Head klasifikasi:** `GlobalAveragePooling2D` → `Dropout(rate=0.3)` → `Dense(256, activation="relu")` → `Dense(4, activation="softmax")`.
- **Preprocessing:** `keras.applications.resnet50.preprocess_input` (ResNet50/ImageNet channel centering, **bukan** pembagian dengan 255).
- **Compile config di berkas:** `loss=categorical_crossentropy`, `metrics=['accuracy']`; saat inferensi aplikasi memuat model dengan `compile=False`.
- **Output:** 4 probabilitas yang berjumlah 1 (softmax).

> File `.keras` hanya berisi `metadata.json` (`keras_version`, `date_saved`), `config.json`, dan bobot; **tidak** menyimpan nama kelas atau `class_indices`. Pemetaan indeks kelas di bawah diverifikasi secara empiris terhadap sampel berlabel dari dataset PlantVillage (238/240 prediksi benar pada 60 gambar per kelas; lihat `MODEL_SETUP.md`). Urutan ini **tidak diubah** dan tidak boleh diubah tanpa bukti dari proses pelatihan asli.

### Pemetaan indeks output (urutan `CLASS_NAMES` di `app.py`)

| Index | `CLASS_NAMES` | Label UI | Ikon |
| ---: | --- | --- | --- |
| 0 | `Tomato_healthy` | Healthy | 🌿 |
| 1 | `Tomato_Early_blight` | Early Blight | 🍂 |
| 2 | `Tomato_Late_blight` | Late Blight | 🟤 |
| 3 | `Tomato_Bacterial_spot` | Bacterial Spot | 🦠 |

---

## 4. Empat Kelas Klasifikasi

| Kelas | Nama tampilan | Keterangan singkat (dari `DISEASE_INFO` di `app.py`) |
| --- | --- | --- |
| `Tomato_healthy` | 🌿 Healthy | Tidak ada indikasi penyakit; daun umumnya hijau tanpa bercak mencolok. |
| `Tomato_Early_blight` | 🍂 Early Blight | Umumnya `Alternaria solani`; bercak cokelat dengan pola lingkaran konsentris. |
| `Tomato_Late_blight` | 🟤 Late Blight | `Phytophthora infestans`; bercak gelap tidak beraturan. |
| `Tomato_Bacterial_spot` | 🦠 Bacterial Spot | Terkait bakteri `Xanthomonas`; bercak kecil gelap, terkadang disertai penguningan. |

Deskripsi penyebab, gejala, dan penanganan umum ditampilkan pada bagian **Disease Information Center** sebagai informasi edukatif, bukan resep perlakuan definitif.

---

## 5. Struktur Direktori

```text
TomatoCare/
├── .gitignore                 # Mengecualikan venv/, models/, *.keras, secrets, cache
├── .streamlit/
│   └── config.toml            # maxUploadSize = 10 (MB)
├── README.md                  # Dokumentasi utama proyek
├── MODEL_SETUP.md             # Panduan memperoleh & memverifikasi model
├── DEPLOYMENT.md              # Panduan deployment (Streamlit Community Cloud)
├── requirements.txt           # Dependensi dengan versi pin
├── app.py                     # Aplikasi Streamlit (titik masuk utama)
├── models/
│   └── resnet50_tomato_clean_final.keras   # Model utama (diunduh terpisah, diabaikan Git)
└── tests/
    ├── helpers.py             # Utilitas & fixture bersama untuk pengujian
    ├── test_basics.py         # Import, kompilasi, struktur, model
    ├── test_model_download.py # Unduh otomatis & validasi SHA-256 model
    ├── test_image_upload.py   # Validasi & error handling unggahan
    ├── test_prediction.py     # Preprocessing, prediksi, urutan kelas
    ├── test_cache.py          # Cache SHA-256 & penanganan cache rusak
    ├── test_history_clear.py  # Riwayat, reset, unggah ulang
    └── test_ui.py             # Elemen antarmuka & regresi
```

Direktori `assets/` tidak berisi berkas dan tidak diperlukan oleh aplikasi.

---

## 6. Persyaratan Sistem

- **Python 3.11** (dikonfirmasi pada 3.11.9; disarankan dengan *virtual environment*).
- Koneksi internet saat instalasi dependensi dan saat mengunduh model pertama kali.
- RAM disarankan ≥ 2 GB (pemuatan ResNet50 + TensorFlow; inferensi berjalan pada CPU bila tanpa GPU).
- Ruang disk ± 300–500 MB untuk dependensi dan file model (~207 MiB).
- Browser modern untuk mengakses antarmuka Streamlit.

---

## 7. Instalasi (untuk pengguna yang baru clone)

```bash
# 1. Clone repository
git clone https://github.com/daffaiman/TomatoCare.git
cd TomatoCare

# 2. Buat dan aktifkan virtual environment
python -m venv venv

# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Windows (Command Prompt):
venv\Scripts\activate.bat
# macOS / Linux:
source venv/bin/activate

# 3. Instal dependensi
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> Jika `Activate.ps1` ditolak oleh kebijakan eksekusi PowerShell, jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` terlebih dahulu, atau gunakan `venv\Scripts\activate.bat` dari Command Prompt.

---

## 8. Mendapatkan dan Menempatkan Model

Model **tidak** ikut ter-commit ke Git (melebihi batas 100 MiB per file GitHub dan sengaja dikecualikan oleh `.gitignore`). Aplikasi mengunduh model utama secara otomatis dari **GitHub Release v2.0.0** ke `models/resnet50_tomato_clean_final.keras` saat prediksi pertama memerlukan model, dengan streaming, pengecekan ukuran (`197878855` byte), dan verifikasi SHA-256 sebelum memuat. Jika unduhan gagal atau checksum tidak cocok, aplikasi menampilkan pesan error yang jelas dan **tidak** memuat berkas yang tidak valid. **Release v1.0.0 (model lama `resnet50_tomato_final.keras`) tetap dipertahankan** untuk referensi/rollback, tetapi bukan model default aplikasi saat ini.

- URL: `https://github.com/daffaiman/TomatoCare/releases/download/v2.0.0/resnet50_tomato_clean_final.keras`
- Ukuran: `197878855` byte
- SHA-256: `bf901d88a6b5387b5078dff8c7d3508b4281c3dd667aebd244a925c156c8d1bf`

Letakkan berkas di:

```text
TomatoCare/models/resnet50_tomato_clean_final.keras
```

Contoh unduhan via PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest `
  -Uri "https://github.com/daffaiman/TomatoCare/releases/download/v2.0.0/resnet50_tomato_clean_final.keras" `
  -OutFile "models/resnet50_tomato_clean_final.keras"
Get-FileHash -Algorithm SHA256 "models/resnet50_tomato_clean_final.keras"
```

Contoh via `curl` (macOS/Linux/Git Bash):

```bash
mkdir -p models
curl -L -o models/resnet50_tomato_clean_final.keras \
  "https://github.com/daffaiman/TomatoCare/releases/download/v2.0.0/resnet50_tomato_clean_final.keras"
sha256sum models/resnet50_tomato_clean_final.keras
```

Langkah manual di atas bersifat opsional (misalnya untuk menyiapkan model sebelum aplikasi dijalankan). Detail lengkap dan pemecahan masalah ada di **`MODEL_SETUP.md`**. Bila pengunduhan otomatis gagal, aplikasi menampilkan pesan error yang jelas beserta tautan unduhan (tidak menampilkan traceback internal).

---

## 9. Menjalankan Aplikasi

Dari direktori `TomatoCare` dengan virtual environment aktif:

```bash
streamlit run app.py
```

Streamlit membuka aplikasi di `http://localhost:8501`. `MODEL_PATH` menggunakan path absolut yang dihitung dari lokasi `app.py`, sehingga aplikasi tetap menemukan model meski dijalankan dari direktori lain.

Konfigurasi `.streamlit/config.toml` menetapkan `maxUploadSize = 10` (MB), selaras dengan batas di `app.py`.

---

## 10. Cara Menggunakan Aplikasi

1. Buka halaman **Dashboard**; lihat ringkasan jumlah prediksi, jumlah kelas, dan arsitektur model.
2. Pada panel **Disease Detection**, klik *Browse files* dan pilih gambar daun tomat berformat **JPG, JPEG, atau PNG** (maks. **10 MB**).
3. Gambar yang valid ditampilkan dengan pesan sukses; aplikasi menjalankan ResNet50 (indikator *spinner* hanya muncul saat inferensi benar-benar diperlukan).
4. Lihat **Detection Result**: kelas terprediksi, deskripsi, *confidence*, bar progress, dan diagram probabilitas tiap kelas.
5. Baca **Disease Information Center** untuk informasi umum tiap kelas.
6. Lihat **Prediction History** untuk daftar prediksi selama sesi; tombol **🗑️ Hapus Riwayat** mengosongkan riwayat.

> **Navigasi sidebar** saat ini bersifat informatif (daftar bagian halaman), bukan tombol perpindahan halaman: seluruh bagian ditampilkan dalam satu halaman yang bisa digulir.

---

## 11. Hasil Prediksi dan Confidence

- `predict_image()` mengambil argmax dari vektor softmax 4 elemen: `predicted_index = int(np.argmax(probabilities))`, lalu `CLASS_NAMES[predicted_index]`.
- **Confidence** adalah nilai probabilitas pada indeks terpilih (`probabilities[predicted_index] × 100%`).
- **Probabilitas Setiap Kelas** menampilkan keempat nilai softmax yang berjumlah ≈ 1.
- Probabilitas keluaran model **bukan jaminan diagnosis**; kualitas foto, pencahayaan, dan kemiripan visual antarpenyakit memengaruhi hasil.

---

## 12. Cache Prediksi dan Riwayat

- **Cache (`st.session_state.prediction_cache`):** dictionary per-sesi dengan kunci `hashlib.sha256(uploaded_file.getvalue()).hexdigest()` dan nilai `(predicted_class, confidence, [float, ...])` — hanya nilai primitif, tanpa objek PIL/NumPy/model. Gambar yang sama tidak diprediksi ulang pada rerun Streamlit. Entri rusak/tidak valid diabaikan dan dihitung ulang oleh `is_valid_prediction()`.
- **`processed_files`:** set hash untuk mencegah satu gambar masuk berkali-kali ke riwayat akibat rerun.
- **Riwayat (`prediction_history`):** daftar dict (`Waktu`, `Nama Gambar`, `Hasil Prediksi`, `Confidence`) yang **hanya berada dalam sesi browser** dan hilang saat sesi ditutup.
- **Hapus Riwayat:** mengosongkan `prediction_history` dan `processed_files`, menandai unggahan aktif agar tidak otomatis masuk lagi pada rerun, serta **mempertahankan `prediction_cache`**. Gambar yang sama dapat dicatat kembali bila diunggah ulang secara eksplisit, tanpa inferensi ulang.

---

## 13. Penanganan Gambar Tidak Valid

Batas dan pemeriksaan yang diterapkan (`load_valid_image()`):

- Ukuran berkas maksimal **10 MB** (`max_upload_size` pada widget + pengecekan server-side).
- Jumlah piksel maksimal **25.000.000** (~5000 × 5000) melalui `Image.MAX_IMAGE_PIXELS`; `DecompressionBombWarning` diperlakukan sebagai error.
- `ImageFile.LOAD_TRUNCATED_IMAGES = False` agar berkas terpotong ditolak.
- File kosong, format tak dikenal (`UnidentifiedImageError`), data terkorupsi/terpotong (`OSError`), serta error decode lain ditangkap dan ditampilkan sebagai pesan `st.error` berbahasa Indonesia.
- `opened.load()` memaksa decoding seluruh piksel sebelum `.convert("RGB")`; gambar RGB, RGBA, dan grayscale dikonversi aman ke RGB.
- Saat unggahan tidak valid, prediksi dibatalkan ("Prediksi dibatalkan karena gambar tidak valid."), riwayat/cache tidak berubah, dan aplikasi tetap berjalan.

---

## 14. Batasan Aplikasi

- Prototipe identifikasi awal; **bukan** pengganti pemeriksaan ahli atau uji laboratorium.
- Riwayat dan cache bersifat per-sesi (tidak tersimpan di database/disk).
- Model **tidak** disertakan dalam repository; aplikasi mengunduhnya otomatis pada prediksi pertama (membutuhkan akses internet), atau dapat disiapkan manual sesuai Bagian 8.
- Inferensi ResNet50 pada CPU dapat memakan beberapa detik pada permintaan pertama (pemuatan model).
- Hanya menerima JPG/JPEG/PNG ≤ 10 MB dan ≤ 25 MP.
- Pemetaan indeks kelas tidak tertanam pada file `.keras`; jika model dilatih ulang dengan urutan kelas lain, `CLASS_NAMES` wajib disesuaikan.
- Navigasi sidebar bersifat statis/informatif; tidak ada multipage routing.
- Belum ada autentikasi, penyimpanan permanen, atau endpoint API.

---

## 15. Informasi Dataset

Berdasarkan dokumentasi proyek EDA terkait (`analisis-penyakit-daun-tomat/README.md` dan notebook EDA-nya), dataset yang digunakan berasal dari **PlantVillage**:

- Sumber: https://github.com/spMohanty/PlantVillage-Dataset
- Empat kelas daun tomat, total **6.627** gambar (JPEG, 256 × 256, RGB):

| Kelas | Jumlah Gambar |
| --- | ---: |
| `Tomato_Bacterial_spot` | 2.127 |
| `Tomato_Early_blight` | 1.000 |
| `Tomato_Late_blight` | 1.909 |
| `Tomato_healthy` | 1.591 |

Dataset **tidak** disimpan di repository TomatoCare. Rincian pembagian train/validation/test, hyperparameter pelatihan, dan metrik evaluasi pelatihan **tidak terdokumentasi** di repository ini, sehingga tidak diklaim di sini.

---

## 16. Pengembang dan Lisensi

- Repository: https://github.com/daffaiman/TomatoCare (akun GitHub `daffaiman`, publik).
- **Lisensi:** belum ada file `LICENSE` di repository; status lisensi belum dideklarasikan. Informasi ini perlu ditambahkan pemilik proyek sebelum distribusi lebih lanjut.

---

## 17. Pengujian

Gunakan `unittest` bawaan Python (tanpa dependensi tambahan) dari direktori proyek dengan virtual environment aktif:

```bash
python -m unittest discover -s tests -v
```

Suite mencakup `test_basics.py` (impor, kompilasi, struktur, dependensi, model), `test_model_download.py` (penyediaan & verifikasi model), `test_image_upload.py` (validasi unggahan), `test_prediction.py` (preprocessing & urutan kelas), `test_cache.py` (cache prediksi), `test_history_clear.py` (riwayat), dan `test_ui.py` (antarmuka & regresi), dengan `tests/helpers.py` sebagai utilitas bersama.

Pengujian model asli pada 12 sampel berlabel PlantVillage di `test_prediction.py` hanya dijalankan bila variabel lingkungan `TOMATOCARE_DATASET_DIR` menunjuk ke direktori dataset; bila tidak diatur, pengujian tersebut dilewati dengan alasan yang jelas dan seluruh pengujian lain tetap berjalan. Detail verifikasi model ada di `MODEL_SETUP.md`, sedangkan checklist pemeriksaan setelah deployment ada di `DEPLOYMENT.md` bagian 6.
