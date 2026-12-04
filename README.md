@'
# TomatoCare AI

Aplikasi web berbasis Artificial Intelligence untuk membantu mengidentifikasi penyakit pada daun tomat menggunakan model Deep Learning ResNet50.

## Tentang Project

TomatoCare merupakan aplikasi klasifikasi citra daun tomat yang dikembangkan menggunakan Python dan Streamlit. Aplikasi ini menggunakan model ResNet50 untuk mengenali empat kategori kondisi daun tomat.

## Kategori Klasifikasi

1. Tomato Bacterial Spot
2. Tomato Early Blight
3. Tomato Late Blight
4. Tomato Healthy

## Fitur

- Upload gambar daun tomat.
- Prediksi kategori penyakit daun tomat.
- Menampilkan hasil klasifikasi.
- Informasi mengenai kategori penyakit.
- Riwayat prediksi selama sesi aplikasi.

## Teknologi

- Python 3.11
- Streamlit 1.68.0
- TensorFlow 2.20.0
- Keras 3.13.2
- NumPy 2.4.6
- Pillow 11.3.0
- ResNet50

## Struktur Project

```text
TomatoCare/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
└── models/
    └── resnet50_tomato_final.keras