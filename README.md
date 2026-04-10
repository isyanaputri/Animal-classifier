# Animal-classifier AI

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)

Proyek ini adalah sistem klasifikasi wajah hewan (Kucing, Anjing, dan Hewan Liar) menggunakan **Deep Learning** dengan arsitektur **MobileNetV2**. Fokus utama proyek ini adalah melakukan optimalisasi model dari kondisi **Overfitting** menjadi **Good Fit**.

---

## 🚀 Fitur Utama
* **Transfer Learning:** Menggunakan pre-trained model MobileNetV2 untuk ekstraksi fitur yang akurat.
* **Good Fit Architecture:** Optimalisasi menggunakan Dropout dan Data Augmentation.
* **Interactive UI:** Deploy sederhana menggunakan Streamlit dengan tema *Clean White-Blue*.
* **Early Stopping:** Mencegah overfitting dengan mekanisme *Patience*.

---

## 📈 Analisis Optimalisasi (Overfitting to Good Fit)

Awalnya, model mengalami **Overfitting** (Akurasi training tinggi, namun akurasi validasi rendah/tidak stabil). Berikut adalah langkah-langkah penyelesaiannya:

### 1. Perubahan Arsitektur & Regularisasi
* **MobileNetV2:** Mengganti CNN manual dengan MobileNetV2 yang jauh lebih efisien dan kuat dalam mengenali pola visual.
* **Dropout Layer (0.2):** Menambahkan layer Dropout pada classifier untuk mencegah neuron menghafal data secara spesifik, sehingga model lebih general.

### 2. Manajemen Pelatihan
* **Patience = 5:** Menerapkan mekanisme Early Stopping. Jika *Validation Loss* tidak membaik selama 5 epoch, pelatihan berhenti otomatis untuk mencegah model "terlalu lama belajar" hingga menghafal noise.
* **Epochs = 20:** Memberikan batas waktu pelatihan yang cukup bagi model untuk mencapai titik konvergensi optimal.

### 3. Hasil Akhir (Grafik)
Setelah optimalisasi, grafik menunjukkan kondisi **Good Fit**:
* **Loss:** Kurva Training dan Validation menurun bersamaan tanpa celah lebar.
* **Accuracy:** Kedua kurva stabil di angka tinggi (>97%) dan saling berhimpitan.

---

## 🛠️ Cara Menjalankan Project

### 1. Persiapan Model
Pastikan kamu memiliki file model yang sudah di-train:
`animal_classifier_optimized.pth`

### 2. Install Library
##### pip install streamlit torch torchvision pillow

### 3. Jalankan Aplikasi
bash
##### streamlit run app.py



