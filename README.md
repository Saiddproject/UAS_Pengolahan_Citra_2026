# 🚗 Digital Image Processing - Vehicle Theme

> **Implementasi Teknik Pengolahan Citra Digital untuk Peningkatan Kualitas dan Analisis Gambar Kendaraan**

<p align="center">

![Python](https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8.1-green?style=for-the-badge&logo=opencv)
![NumPy](https://img.shields.io/badge/NumPy-1.24-orange?style=for-the-badge&logo=numpy)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-red?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

</p>

---

# 📑 Daftar Isi

- [Deskripsi Proyek](#-deskripsi-proyek)
- [Identitas Mahasiswa](#-identitas-mahasiswa)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Struktur Folder](#-struktur-folder)
- [Cara Menjalankan](#-cara-menjalankan)
- [Teknologi](#-teknologi-yang-digunakan)
- [Hasil Analisis](#-hasil-dan-analisis)
- [Kesimpulan](#-kesimpulan)
- [Daftar Pustaka](#-daftar-pustaka)
- [Kontribusi](#-kontribusi)
- [Lisensi](#-lisensi)
- [Kontak](#-kontak)

---

# 📋 Deskripsi Proyek

Proyek ini merupakan implementasi berbagai teknik **Digital Image Processing (Pengolahan Citra Digital)** menggunakan bahasa **Python** dengan tema **kendaraan**.

Aplikasi dilengkapi **GUI berbasis Tkinter** yang memungkinkan pengguna melakukan pengolahan citra secara interaktif, mulai dari preprocessing, filtering, edge detection hingga segmentasi gambar.

Project ini dibuat sebagai **Tugas Ujian Akhir Semester (UAS)** Mata Kuliah **Pengolahan Citra Digital** Program Studi Teknik Informatika Universitas Pelita Bangsa.

---

# 👨‍🎓 Identitas Mahasiswa

| Keterangan | Isi |
|------------|-----|
| **Nama** | Muhammad Said Abimanyu |
| **NIM** | 312410145 |
| **Kelas** | I241A |
| **Program Studi** | Teknik Informatika |
| **Universitas** | Universitas Pelita Bangsa |
| **Dosen Pengampu** | Dr. Muhamad Fatchan., S.Kom., M.Kom |
| **Semester** | Gasal TA 2025/2026 |

---

# ✨ Fitur Aplikasi

## 🔄 Konversi Citra

- RGB → Grayscale
- RGB → Binary (Otsu Threshold)

---

## ✨ Perbaikan Kualitas

- Histogram Equalization
- Contrast Stretching
- Brightness Adjustment
- Sharpening

---

## 🌀 Filtering

- Mean Filter
- Median Filter
- Gaussian Filter

---

## 🔍 Edge Detection

- Sobel
- Canny
- Prewitt

---

## 🧩 Segmentasi

- Otsu Thresholding
- K-Means Clustering
- Watershed Segmentation

---

## 🖥️ GUI Modern

- Dark Theme
- Sidebar Menu
- Hover Button
- Histogram Viewer
- Batch Processing
- Save Result

---

# 📂 Struktur Folder

```text
UAS_Pengolahan_Citra/
│
├── dataset/
│   ├── mobil_01.jpg
│   ├── mobil_02.jpg
│   ├── motor_01.jpg
│   ├── bus_01.jpg
│   └── truk_01.jpg
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── filtering.py
│   ├── edge_detection.py
│   └── segmentation.py
│
├── hasil/
│   └── hasil_mobil_01.png
│
├── docs/
│   ├── laporan/
│   └── presentasi/
│
├── app_gui.py
├── main.py
├── requirements.txt
└── README.md
```

---

# 🚀 Cara Menjalankan

## 1. Clone Repository

```bash
git clone https://github.com/muhammadsaidabimanyu/UAS_Pengolahan_Citra.git

cd UAS_Pengolahan_Citra
```

---

## 2. Install Dependency

```bash
pip install -r requirements.txt
```

---

## 3. Siapkan Dataset

Masukkan minimal **20 gambar kendaraan** ke folder:

```
dataset/
```

Format yang didukung:

- JPG
- JPEG
- PNG
- BMP
- TIFF

---

## 4. Jalankan Program

### GUI (Disarankan)

```bash
python app_gui.py
```

### Terminal

```bash
python main.py
```

---

# 🛠️ Teknologi yang Digunakan

| Teknologi | Fungsi |
|------------|--------|
| Python | Bahasa Pemrograman |
| OpenCV | Pengolahan Citra |
| NumPy | Operasi Matriks |
| Matplotlib | Visualisasi |
| Pillow | Pengolahan Gambar |
| Scikit-image | Image Processing |
| Scikit-learn | K-Means Clustering |
| Tkinter | GUI Desktop |

---

# 📊 Hasil dan Analisis

## Perbandingan Deteksi Tepi

| Metode | Kelebihan | Kekurangan |
|----------|-----------|------------|
| Sobel | Cepat | Sensitif Noise |
| Canny | Akurat | Parameter Banyak |
| Prewitt | Sederhana | Sensitif Noise |

---

## Perbandingan Segmentasi

| Metode | Kelebihan | Kekurangan |
|----------|-----------|------------|
| Otsu | Otomatis | Hanya 2 kelas |
| K-Means | Multi Warna | Harus menentukan nilai K |
| Watershed | Memisahkan objek berdempetan | Over-segmentation |

---

# ✅ Kesimpulan

- Preprocessing meningkatkan kualitas citra secara signifikan.
- Histogram Equalization memperbaiki distribusi intensitas.
- Gaussian Filter menghasilkan smoothing terbaik.
- Canny memberikan hasil deteksi tepi paling akurat.
- K-Means efektif untuk segmentasi berdasarkan warna.
- Watershed mampu memisahkan objek yang saling menempel.

---

# 📚 Daftar Pustaka

1. Gonzales, R. C., & Woods, R. E. (2018). *Digital Image Processing (4th Edition)*.
2. Szeliski, R. (2010). *Computer Vision: Algorithms and Applications*.
3. Bradski, G., & Kaehler, A. (2008). *Learning OpenCV*.
4. Putra, D. (2010). *Pengolahan Citra Digital*.
5. Munir, R. (2004). *Pengolahan Citra Digital dengan Pendekatan Algoritmik*.
6. OpenCV Documentation.

---

# 🤝 Kontribusi

Kontribusi sangat terbuka.

1. Fork repository
2. Buat branch baru

```bash
git checkout -b feature/NamaFitur
```

3. Commit perubahan

```bash
git commit -m "Menambahkan fitur baru"
```

4. Push

```bash
git push origin feature/NamaFitur
```

5. Buat Pull Request

---

# 📄 Lisensi

Project ini menggunakan lisensi **MIT License**.

---

# 📬 Kontak

| Keterangan | Isi |
|------------|-----|
| Nama | Muhammad Said Abimanyu |
| NIM | 312410145 |
| Universitas | Universitas Pelita Bangsa |


---

# 🙏 Ucapan Terima Kasih

Terima kasih kepada:

- Dr. Muhamad Fatchan., S.Kom., M.Kom
- Universitas Pelita Bangsa
- Seluruh pihak yang telah membantu penyelesaian proyek ini.

---

<div align="center">

### ⭐ Jangan lupa berikan Star jika repository ini bermanfaat ⭐

Made with ❤️ by **Muhammad Said Abimanyu**

**Teknik Informatika • Universitas Pelita Bangsa**

</div>
