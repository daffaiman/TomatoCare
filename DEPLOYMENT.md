# Panduan Deployment TomatoCare

Dokumen ini menjelaskan persiapan dan langkah deployment **Streamlit Community Cloud** untuk TomatoCare, termasuk penanganan file model berukuran besar.

> **Status jujur:** Deployment online **belum** dilakukan dalam tugas ini. Seluruh langkah di bawah disusun dari konfigurasi dan fakta yang terverifikasi secara lokal, tetapi keberhasilan deployment hanya dapat dinyatakan setelah aplikasi benar-benar di-deploy dan diuji di platform.

---

## 1. Fakta yang sudah terverifikasi

| Aspek | Status |
| --- | --- |
| Repository | `https://github.com/daffaiman/TomatoCare` (**publik**, branch default `main`) |
| Titik masuk | `app.py` |
| Dependensi | `requirements.txt` (5 pin eksak, teruji pada Python 3.11.9) |
| Konfigurasi | `.streamlit/config.toml` ? `[server] maxUploadSize = 10` |
| Path model | Absolut relatif terhadap `app.py`: `<root>/models/resnet50_tomato_clean_final.keras` |
| Model di Git | **Tidak**; `models/` dan `*.keras` dikecualikan oleh `.gitignore` |
| Distribusi model utama | GitHub Release `v2.0.0`, aset `resnet50_tomato_clean_final.keras` (197.878.855 byte, SHA-256 `bf901d88a6b5387b5078dff8c7d3508b4281c3dd667aebd244a925c156c8d1bf`) |
| Model lama | GitHub Release `v1.0.0` (`resnet50_tomato_final.keras`, 216.937.093 byte, SHA-256 `73578e7fa3c004bc8441d713db925edad849ae10eb4c18560b2efb9bf67c4623`) **tetap dipertahankan** untuk referensi/rollback, bukan model default aplikasi |
| Error model hilang | Aplikasi menampilkan pesan jelas + tautan unduhan v2.0.0, tidak menampilkan traceback |
| File rahasia | Tidak ada di repository; `.env`, `secrets.toml` dikecualikan |

---

## 2. Perhatian utama: model ~189 MiB

Streamlit Community Cloud menjalankan aplikasi dari kloning repository GitHub. Karena model **tidak** berada di repository, aplikasi yang di-deploy langsung akan menampilkan pesan:

> "File model tidak ditemukan. Prediksi belum dapat dijalankan."

disertai tautan ke Release v2.0.0. Ini **bukan** bug kode, melainkan konsekuensi dari desain distribusi model terpisah.

GitHub memblokir file > 100 MiB pada Git biasa, sehingga model tidak bisa di-commit langsung. Pilihan yang tersedia:

### Opsi A (direkomendasikan): Git LFS

Dokumentasi resmi Streamlit menyatakan: *"If your GitHub repository uses LFS, it will just work with Streamlit Community Cloud."* Model 189 MiB juga masih di bawah batas file Git LFS GitHub Free (2 GB per file), meskipun kuota bandwidth LFS bulanan perlu diperhatikan.

Langkah pada **branch/repository deployment** (misalnya branch `deploy` atau fork terpisah agar repository utama tetap mengikuti skema Release):

```bash
# 1. Instal Git LFS (https://git-lfs.com/)
git lfs install

# 2. Pastikan file model tidak lagi dikecualikan .gitignore pada branch ini,
#    lalu lintasi ekstensi model ke LFS
git lfs track "models/resnet50_tomato_clean_final.keras"

# 3. Unduh model ke models/ sesuai MODEL_SETUP.md, lalu commit pointer LFS
git add .gitattributes
git add -f models/resnet50_tomato_clean_final.keras
git commit -m "Add model via Git LFS for deployment"
git push
```

Catatan:

- `git add -f` diperlukan bila `models/` masih ada di `.gitignore`. Alternatif yang lebih rapi: hapus baris `models/` dan `*.keras` dari `.gitignore` **hanya pada branch deployment**, lalu lakukan `git add` normal.
- File yang ter-commit ke Git adalah **pointer LFS** (~130 byte), bukan biner 189 MiB; isi biner disimpan di storage LFS GitHub.
- Periksa kuota LFS akun GitHub sebelum push berulang (unduhan/refresh Community Cloud mengonsumsi bandwidth LFS).
- Jika tidak ingin mengubah repository utama, gunakan fork atau branch khusus deployment.

### Opsi B: Unduh model saat runtime (perlu perubahan kode)

Model tetap tidak disimpan di repository; aplikasi mengunduhnya dari URL publik saat startup ke `models/`. **Perubahan ini belum diimplementasikan** karena berpotensi menambah waktu *cold start* ~189 MiB, bergantung pada ketersediaan URL eksternal, serta menyimpan file pada filesystem ephemeral. Bila dipilih, tambahkan logika unduh + verifikasi SHA-256 yang mirip dengan panduan `MODEL_SETUP.md`, lengkapi dependensi/timeout, dan uji batas memori/disk platform.

### Opsi C: Hosting mandiri (VM / container)

Untuk beban produksi atau model yang terus berkembang, pertimbangkan VM/Docker dengan model di volume persisten. Repository ini **belum** menyertakan `Dockerfile` atau konfigurasi infra.

---

## 3. Langkah deployment Streamlit Community Cloud (setelah model tersedia)

1. Pastikan perubahan kode, dokumentasi, `requirements.txt`, dan `.streamlit/config.toml` sudah di-push ke branch yang akan di-deploy.
2. Pastikan model tersedia di branch tersebut melalui **Opsi A** (LFS) atau mekanisme lain yang dipilih.
3. Buka https://share.streamlit.io/ dan login dengan akun GitHub pemilik repository.
4. Pilih **New app** ? **Deploy from a repo**:
   - Repository: `daffaiman/TomatoCare` (atau fork/deploy branch Anda)
   - Branch: pilih branch yang sudah berisi model
   - Main file path: `app.py`
5. Buka **Advanced settings** ? atur **Python version: 3.11** (sesuai versi yang diuji).
6. Klik **Deploy**. Tunggu instalasi `requirements.txt` dan pemuatan model selesai.
7. Buka **Manage app ? Logs** untuk memastikan tidak ada error saat `keras.models.load_model`.

> Streamlit Community Cloud membaca `.streamlit/config.toml` dari root repository, sehingga `maxUploadSize = 10` akan aktif otomatis.

---

## 4. Dependensi dan kompatibilitas

`requirements.txt`:

```text
streamlit==1.68.0
tensorflow==2.22.0
keras==3.15.1
numpy==2.4.6
Pillow==11.3.0
```

- Semua library di atas benar-benar diimpor/digunakan oleh `app.py` (langsung atau sebagai backend Keras); tidak ada dependensi yang tidak terpakai.
- Kombinasi versi ini teruji lokal pada **Python 3.11.9** (lihat laporan pengujian `tests/`). Karena pin eksak, hindari mengubah satu versi tanpa menguji ulang seluruh suite.
- TensorFlow menghasilkan pesan informasi oneDNN/`tf.reset_default_graph` di log; itu bukan error aplikasi.

---

## 5. Keamanan dan stabilitas

- **Input:** `st.file_uploader` membatasi `type=["jpg","jpeg","png"]` dan `max_upload_size=10`; server-side `load_valid_image()` memeriksa file kosong, ukuran > 10 MB, `MAX_IMAGE_PIXELS = 25_000_000`, `DecompressionBombWarning/Error`, `UnidentifiedImageError`, `OSError`, `ValueError`, memaksa `opened.load()`, lalu `.convert("RGB")`.
- **Error:** tidak ada traceback internal yang ditampilkan ke pengguna; error model hilang diberi petunjuk yang jelas.
- **State:** `prediction_cache`, `processed_files`, `prediction_history`, `cleared_upload_file_id` seluruhnya berada di `st.session_state` per-sesi; cache hanya berisi tipe primitif.
- **Rahasia:** tidak ada API key/credential di kode; `.gitignore` mengecualikan `.env`, `.env.*`, dan `secrets.toml`. Jangan menaruh credential di `app.py`.
- **Akses:** aplikasi **tidak** memiliki autentikasi; jangan mempublikasikannya untuk data sensitif tanpa menambahkan kontrol akses (mis. Streamlit password/SSO di pengaturan Community Cloud).

---

## 6. Checklist verifikasi setelah deployment

Lakukan pengujian nyata pada URL hasil deployment:

1. Halaman terbuka, hero/dashboard, sidebar, dan 4 expander **Disease Information** tampil.
2. Unggah PNG valid (? 10 MB) ? muncul "Gambar berhasil dimuat" dan hasil prediksi dengan 4 probabilitas; tidak ada error di log.
3. Rerun (interaksi lain / refresh ringan) ? tidak ada inferensi ulang untuk gambar yang sama; riwayat tidak bertambah ganda.
4. Klik **??? Hapus Riwayat** ? riwayat kosong, tidak otomatis terisi kembali; unggah ulang gambar yang sama ? tercatat lagi tanpa error.
5. Unggah file rusak/kosong/terpotong/> 10 MB ? pesan error ramah, aplikasi tetap berjalan.
6. Periksa **Manage app ? Logs** untuk OOM, timeout, atau kegagalan unduh LFS.
7. Uji pada layar sempit (mobile browser) untuk memastikan kolom/tabel tetap dapat digulir.

---

## 7. Batasan platform yang perlu diperhatikan

- Tanpa model di branch deployment, prediksi tidak berjalan (lihat Bagian 2).
- Community Cloud menggunakan container dengan resource terbatas; ResNet50 ~189 MiB dapat memicu *cold start* lambat atau kehabisan memori pada paket/gratis tertentu.
- Kuota bandwidth Git LFS dan batas ukuran unggahan/penyimpanan platform dapat berubah; verifikasi kebijakan terbaru GitHub dan Streamlit sebelum produksi.
- Riwayat tidak persisten antar-sesi/pengguna; dibutuhkan database bila fitur tersebut diperlukan di produksi.
