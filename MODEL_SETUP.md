# Panduan Penyiapan Model TomatoCare

Dokumen ini menjelaskan cara memperoleh, memverifikasi, dan menempatkan file model `resnet50_tomato_clean_final.keras` yang dibutuhkan oleh `app.py`.

## 1. Mengapa model tidak ada di repository?

- Ukuran file model utama adalah **197.878.855 byte (~189 MiB)**, melebihi batas GitHub **100 MiB per file** untuk Git biasa.
- `.gitignore` secara sengaja mengecualikan `models/`, `*.keras`, `*.h5`, `*.hdf5`, dan `*.pb`.
- Model didistribusikan terpisah melalui **GitHub Release**. Jangan memaksa commit file `.keras` ke Git biasa.
- **Release v1.0.0 (model lama `resnet50_tomato_final.keras`) tetap dipertahankan** untuk referensi/rollback. Model default aplikasi saat ini adalah aset Release v2.0.0.

## 2. Sumber model yang terverifikasi

Sumber resmi model utama yang diverifikasi dari repository `daffaiman/TomatoCare`:

| Item | Nilai |
| --- | --- |
| Release | `TomatoCare AI v2.0.0` (tag `v2.0.0`) |
| Nama aset | `resnet50_tomato_clean_final.keras` |
| URL unduhan | `https://github.com/daffaiman/TomatoCare/releases/download/v2.0.0/resnet50_tomato_clean_final.keras` |
| Ukuran | `197878855` byte |
| SHA-256 | `bf901d88a6b5387b5078dff8c7d3508b4281c3dd667aebd244a925c156c8d1bf` |

Model lama (tetap dipertahankan, bukan default):

| Item | Nilai |
| --- | --- |
| Release | `TomatoCare AI v1.0.0` (tag `v1.0.0`) |
| Nama aset | `resnet50_tomato_final.keras` |
| URL unduhan | `https://github.com/daffaiman/TomatoCare/releases/download/v1.0.0/resnet50_tomato_final.keras` |
| Ukuran | `216937093` byte |
| SHA-256 | `73578e7fa3c004bc8441d713db925edad849ae10eb4c18560b2efb9bf67c4623` |

## 3. Penyediaan model

### Otomatis oleh aplikasi (default)

Saat prediksi pertama memerlukan model, `app.py` memeriksa `MODEL_PATH`. Jika berkas belum ada (atau ukuran/SHA-256-nya tidak sesuai), aplikasi mengunduh aset v2.0.0 secara streaming (`requests.get(..., stream=True, timeout=(10, 60))`, potongan 1 MiB, batas total 600 detik) ke berkas sementara di folder `models/`, memvalidasi ukuran `197878855` byte dan SHA-256 `bf901d88...c8d1bf`, lalu memindahkannya secara atomik ke `MODEL_PATH`. Berkas yang gagal validasi dibuang dan **tidak pernah dimuat**. Berkat `@st.cache_resource` dan penyimpanan di disk, pengunduhan tidak diulang pada prediksi berikutnya. Jika unduhan gagal, panel hasil menampilkan pesan error beserta tautan Release v2.0.0 dan aplikasi tetap berjalan.

### Manual (opsional)

Anda dapat menyiapkan berkas lebih dulu agar tidak ada waktu tunggu unduhan pada prediksi pertama.

#### PowerShell (Windows)

```powershell
cd "C:\S2 Ilmu Komputer\Data Science\TomatoCare"
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest `
  -Uri "https://github.com/daffaiman/TomatoCare/releases/download/v2.0.0/resnet50_tomato_clean_final.keras" `
  -OutFile "models\resnet50_tomato_clean_final.keras"
Get-FileHash -Algorithm SHA256 "models\resnet50_tomato_clean_final.keras"
```

#### curl (macOS / Linux / Git Bash)

```bash
mkdir -p models
curl -L --fail -o models/resnet50_tomato_clean_final.keras \
  "https://github.com/daffaiman/TomatoCare/releases/download/v2.0.0/resnet50_tomato_clean_final.keras"
sha256sum models/resnet50_tomato_clean_final.keras
```

#### Browser

1. Buka https://github.com/daffaiman/TomatoCare/releases/tag/v2.0.0
2. Unduh aset `resnet50_tomato_clean_final.keras` pada bagian **Assets**.
3. Pindahkan berkas ke `TomatoCare/models/resnet50_tomato_clean_final.keras`.

### Verifikasi

Bandingkan hash hasil perintah di atas dengan:

```text
bf901d88a6b5387b5078dff8c7d3508b4281c3dd667aebd244a925c156c8d1bf
```

Pastikan juga ukuran berkas `197878855` byte. Jika berbeda, unduh ulang.

## 4. Lokasi yang dibaca aplikasi

`app.py` menghitung lokasi model secara absolut dari lokasi berkasnya:

```python
MODEL_PATH = Path(__file__).resolve().parent / "models" / "resnet50_tomato_clean_final.keras"
```

Jadi, meskipun `streamlit run` dipanggil dari direktori lain, aplikasi tetap mencari:

```text
<direktori app.py>/models/resnet50_tomato_clean_final.keras
```

Folder `models/` dibuat otomatis bila belum ada. Jika berkas belum ada, aplikasi mengunduhnya otomatis sesuai Bagian 3; bila pengunduhan/validasi gagal, panel hasil prediksi menampilkan pesan error yang jelas beserta tautan Release v2.0.0 dan arahan untuk melihat `MODEL_SETUP.md`, tanpa memuat model yang tidak valid dan tanpa crash.

## 5. Spesifikasi model (terverifikasi dari arsip `.keras`)

- Format: Keras 3 `.keras` (zip berisi `metadata.json`, `config.json`, `model.weights.h5`).
- Backbone: ResNet50 (179 layer: `conv1_pad` ? `conv5_block3_out`).
- Input: `(None, 224, 224, 3)`.
- Head: `GlobalAveragePooling2D` ? `Dense(256, relu)` ? `Dropout(0.3)` ? `Dense(4, softmax)`.
- Output: `(None, 4)`.
- Preprocessing: `keras.applications.resnet50.preprocess_input` (RGB, resize 224 ? 224, **tanpa** pembagian 255 tambahan).
- Load saat inferensi: `keras.models.load_model(MODEL_PATH, compile=False)` dengan `@st.cache_resource`.

## 6. Pemetaan indeks kelas

Arsip model **tidak** berisi `class_names`, `class_indices`, atau `class_to_index`. Pemetaan yang digunakan `app.py` (dan **tidak diubah**):

| Index | `CLASS_NAMES` | Label UI |
| ---: | --- | --- |
| 0 | `Tomato_healthy` | Healthy |
| 1 | `Tomato_Early_blight` | Early Blight |
| 2 | `Tomato_Late_blight` | Late Blight |
| 3 | `Tomato_Bacterial_spot` | Bacterial Spot |

**Bukti empiris (hasil pemeriksaan sebelumnya, bukan suite otomatis):** pada satu sesi pemeriksaan sebelumnya, model asli dijalankan pada 60 gambar per kelas (240 gambar) dari dataset PlantVillage lokal dengan preprocessing identik `app.py` dan menghasilkan **238/240 (99,2%)** prediksi sesuai pemetaan di atas, dengan probabilitas mendekati satu untuk hampir semua sampel. Dari 2 ketidaksesuaian pada pemeriksaan tersebut, salah satu yang tercatat adalah sampel `Tomato_Late_blight` yang diprediksi sebagai `Tomato_Early_blight` (indeks 1). Pemeriksaan ulang singkat pada dua subset deterministik lain (60 gambar per kelas) menghasilkan 240/240, sehingga angka 238/240 bergantung pada sampel yang dipilih.

**Pengujian otomatis yang tersedia di repository:** `tests/test_prediction.py` (`PredictionUnitTests.test_real_model_on_labeled_dataset_samples`) memuat model asli dan memeriksa **12 sampel berlabel** (3 gambar per kelas) untuk memastikan urutan indeks kelas tidak bergeser. Pengujian ini hanya berjalan bila variabel lingkungan `TOMATOCARE_DATASET_DIR` diatur ke direktori dataset PlantVillage; jika tidak diatur, pengujian dilewati dengan alasan yang jelas sementara pengujian lain tetap berjalan.

**Keterbatasan:** kedua pemeriksaan tersebut hanya mengonfirmasi pemetaan indeks pada sampel terbatas, **bukan** akurasi model pada seluruh dataset dan bukan evaluasi akhir pelatihan. Urutan alphabetical folder dataset (`Bacterial_spot`, `Early_blight`, `healthy`, `Late_blight`) dan `LabelEncoder` di proyek EDA menghasilkan `0=Bacterial_spot, 1=Early_blight, 2=Late_blight, 3=healthy`, yang **berbeda** pada indeks 0 dan 3 dari perilaku model aktual. Karena tidak ada skrip pelatihan atau metadata label di repository, pemetaan di atas ditetapkan berdasarkan validasi empiris, bukan dokumentasi pelatihan. Jika model dilatih ulang, verifikasi ulang pemetaan sebelum mengubah `CLASS_NAMES`.

## 7. Pemecahan masalah

| Gejala | Penyebab / Solusi |
| --- | --- |
| Pesan "Model gagal disiapkan ..." | Unduhan otomatis gagal (koneksi/timeout/HTTP) atau ukuran/SHA-256 tidak cocok. Periksa internet lalu coba lagi; atau unduh manual sesuai Bagian 3. |
| Error saat `load_model` / file gagal dibuka | Berkas lokal rusak; aplikasi mencoba mengunduh ulang otomatis. Bila masih gagal, cek SHA-256 dan ukuran lalu unduh manual. |
| Rerun Streamlit tidak mengunduh ulang model | Normal: model tersimpan di `MODEL_PATH` dan `@st.cache_resource` menjaga pemuatan sekali per proses. |
| `ModuleNotFoundError` saat memuat model | Jalankan `pip install -r requirements.txt` di virtual environment yang aktif (Keras 3.15.1 + TensorFlow 2.22.0). |
| Prediksi terasa lambat pada CPU | Normal untuk ResNet50 (~189 MiB); pemuatan hanya sekali per proses berkat `@st.cache_resource`. |
