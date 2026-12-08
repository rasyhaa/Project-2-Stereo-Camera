# Stereo Camera Measurement

Proyek ini merupakan implementasi sistem pengukuran dimensi dan jarak objek menggunakan **Stereo Camera** dengan memanfaatkan pengolahan citra digital. Sistem menggunakan dua kamera yang ditempatkan secara berdampingan untuk memperoleh dua citra dari sudut pandang berbeda. Perbedaan posisi objek pada kedua citra tersebut digunakan untuk menghitung informasi kedalaman (_depth_) dan koordinat tiga dimensi.

Proyek ini dikembangkan sebagai bagian dari mata kuliah **Pengolahan Citra dan Video**.

## Tujuan Proyek

1. Melakukan kalibrasi kamera kiri dan kanan untuk memperoleh parameter intrinsik dan ekstrinsik kamera.
2. Melakukan stereo rectification agar citra dari kedua kamera memiliki garis epipolar yang sejajar.
3. Menghasilkan disparity map berdasarkan pasangan citra stereo.
4. Mengestimasi jarak objek terhadap kamera menggunakan informasi disparity.
5. Melakukan pengukuran koordinat tiga dimensi objek berdasarkan titik yang dipilih pada citra.

## Fitur Utama

- Stereo camera calibration.
- Stereo video recording menggunakan dua webcam.
- Image rectification untuk menyelaraskan citra kiri dan kanan.
- Disparity map generation menggunakan StereoSGBM.
- Depth estimation berdasarkan hubungan disparity dan jarak.
- Pengukuran koordinat 3D menggunakan pemilihan titik secara manual.
- Visualisasi hasil rectification, disparity, dan pengukuran objek.
- Penyimpanan hasil pengukuran dalam format CSV pada fitur pengukuran otomatis.

## Teknologi yang Digunakan

| Teknologi      | Fungsi                                                                |
| -------------- | --------------------------------------------------------------------- |
| Python         | Bahasa pemrograman utama                                              |
| OpenCV         | Pengolahan citra, kalibrasi, rectification, disparity, dan pengukuran |
| NumPy          | Operasi numerik dan pengolahan matriks                                |
| Stereo Camera  | Pengambilan citra dari dua sudut pandang                              |
| Git dan GitHub | Version control dan dokumentasi proyek                                |

## Struktur Repository

```text
Project-2-Stereo-Camera/
│
├── gambar/
│   ├── disparity.png
│   ├── measurament.png
│   └── rectification.png
│
├── output/
│   ├── disparity/
│   │   └── disparity.mp4
│   │
│   ├── heatmap/
│   │   └── depth_heatmap.mp4
│   │
│   ├── measurement/
│   │   ├── automatic_measurement.csv
│   │   └── automatic_measurement.mp4
│   │
│   └── rectified/
│       ├── left_rectified.mp4
│       ├── right_rectified.mp4
│       └── stereo_rectified.mp4
│
├── videos/
│   ├── left_video_*.mp4
│   └── right_video_*.mp4
│
├── check_videos.py
├── record_stereo_video.py
├── requirements.txt
├── stereo_3d_measurement_click.py
├── stereo_calibration.yaml
├── stereo_disparity.py
├── stereo_measurement.py
├── stereo_rectification.py
├── test_camera.py
├── .gitignore
└── README.md
```

Folder `gambar/` berisi dokumentasi visual hasil pemrosesan. Folder `videos/` menyimpan video asli dari kamera kiri dan kanan, sedangkan folder `output/` menyimpan hasil pemrosesan sistem.

File `stereo_calibration.yaml` menyimpan parameter hasil kalibrasi kamera stereo yang digunakan dalam proses rectification dan perhitungan kedalaman.

## Instalasi dan Persiapan

### 1. Clone Repository

```bash
git clone https://github.com/rasyhaa/Project-2-Stereo-Camera.git
cd Project-2-Stereo-Camera
```

### 2. Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan virtual environment pada Linux:

```bash
source .venv/bin/activate
```

Untuk Windows:

```bash
.venv\Scripts\activate
```

### 3. Instalasi Library

Pastikan virtual environment sudah aktif, kemudian jalankan:

```bash
pip install -r requirements.txt
```

Isi `requirements.txt`:

```text
opencv-python>=4.5
numpy>=1.20
```

## Alur Kerja Sistem

Secara umum, sistem pengukuran stereo camera terdiri dari beberapa tahapan, yaitu kalibrasi kamera, pengambilan video stereo, rectification, disparity estimation, depth estimation, dan pengukuran tiga dimensi.

### 1. Kamera Calibration

Kalibrasi dilakukan untuk memperoleh parameter intrinsik dan ekstrinsik dari kamera kiri dan kanan. Proses ini menggunakan pola chessboard dengan ukuran kotak yang telah diketahui.

Parameter yang diperoleh meliputi:

- Camera Matrix: parameter intrinsik kamera.
- Distortion Coefficients: parameter distorsi lensa.
- Rotation Matrix: hubungan orientasi antara kedua kamera.
- Translation Vector: hubungan posisi antara kedua kamera.
- Rectification Matrix: matriks untuk proses penyelarasan citra.
- Projection Matrix: matriks proyeksi yang digunakan dalam perhitungan stereo.

Hasil kalibrasi disimpan dalam file `stereo_calibration.yaml`.

### 2. Stereo Video Recording

Pengambilan video dilakukan menggunakan dua webcam yang berfungsi sebagai kamera kiri dan kamera kanan. Kedua kamera merekam objek secara bersamaan agar pasangan citra memiliki waktu pengambilan yang sesuai.

Jalankan program:

```bash
python record_stereo_video.py
```

Video hasil perekaman disimpan pada folder `videos/` dengan penamaan yang membedakan kamera kiri dan kanan.

### 3. Stereo Rectification

Rectification merupakan proses transformasi citra untuk menyelaraskan garis epipolar pada kedua kamera. Setelah proses ini dilakukan, titik objek yang sama pada citra kiri dan kanan diharapkan berada pada koordinat vertikal yang hampir sama.

Jalankan program:

```bash
python stereo_rectification.py
```

Hasil rectification disimpan pada folder `output/rectified/`.

**Hasil Stereo Rectification**

![Hasil Stereo Rectification](gambar/rectification.png)

### 4. Disparity Map Generation

Disparity merupakan perbedaan posisi horizontal suatu titik objek pada citra kiri dan citra kanan. Nilai disparity digunakan untuk memperoleh informasi kedalaman objek.

Pada proyek ini, perhitungan disparity dilakukan menggunakan algoritma **Semi-Global Block Matching (StereoSGBM)** dari OpenCV.

Jalankan program:

```bash
python stereo_disparity.py
```

Hasil pemrosesan disparity disimpan pada folder `output/disparity/`, sedangkan visualisasi kedalaman disimpan pada folder `output/heatmap/`.

**Hasil Disparity Map**

![Hasil Disparity](gambar/disparity.png)

### 5. Depth Estimation

Depth estimation merupakan proses memperkirakan jarak objek terhadap kamera berdasarkan nilai disparity yang diperoleh dari pasangan citra stereo.

Perhitungan kedalaman menggunakan persamaan:

\[
Z = \frac{f \times B}{d}
\]

Keterangan:

- \(Z\) = jarak atau kedalaman objek.
- \(f\) = focal length kamera dalam piksel.
- \(B\) = baseline atau jarak antara kedua kamera.
- \(d\) = nilai disparity dalam piksel.

Semakin besar nilai disparity, semakin dekat objek terhadap kamera. Sebaliknya, semakin kecil nilai disparity, semakin jauh objek dari kamera.

### 6. Pengukuran Otomatis

Program `stereo_measurement.py` digunakan untuk melakukan pengukuran secara otomatis berdasarkan hasil pengolahan citra stereo. Program ini memanfaatkan deteksi objek dan informasi kedalaman untuk memperkirakan ukuran atau posisi objek.

Jalankan program:

```bash
python stereo_measurement.py
```

Hasil pengukuran otomatis disimpan pada:

```text
output/measurement/
├── automatic_measurement.csv
└── automatic_measurement.mp4
```

File CSV digunakan untuk menyimpan data hasil pengukuran, sedangkan file MP4 digunakan untuk menampilkan visualisasi proses pengukuran.

### 7. Pengukuran 3D Menggunakan Click-Based Measurement

Selain pengukuran otomatis, proyek ini juga menyediakan fitur pengukuran tiga dimensi secara manual melalui pemilihan titik pada citra.

Program `stereo_3d_measurement_click.py` memungkinkan pengguna memilih titik-titik tertentu pada objek untuk memperoleh koordinat spasial berdasarkan informasi disparity dan parameter kalibrasi.

Koordinat hasil pengukuran terdiri dari:

- X: posisi horizontal objek.
- Y: posisi vertikal objek.
- Z: jarak objek terhadap kamera.

Hasil pengukuran dinyatakan dalam satuan sentimeter (cm).

**Hasil Pengukuran 3D**

![Hasil Pengukuran 3D](gambar/measurament.png)

## Hasil Kalibrasi Kamera

Berdasarkan hasil kalibrasi terakhir, diperoleh parameter sebagai berikut:

| Parameter                     |            Hasil |
| ----------------------------- | ---------------: |
| Resolusi kamera               | 640 × 480 piksel |
| Jumlah pasangan citra valid   |               39 |
| Pasangan citra yang digunakan |               32 |
| Pasangan citra yang dibuang   |                7 |
| RMS kamera kiri               |    0.4207 piksel |
| RMS kamera kanan              |    0.4893 piksel |
| RMS stereo                    |    0.6231 piksel |
| Baseline                      |        10.357 cm |

Nilai RMS menunjukkan tingkat kesalahan reproyeksi hasil kalibrasi. Nilai yang relatif kecil menunjukkan hasil kalibrasi yang cukup baik, tetapi belum secara langsung menjamin akurasi pengukuran jarak dan dimensi objek.

## Evaluasi Stereo Rectification

Hasil evaluasi keselarasan garis epipolar sebelum dan sesudah rectification adalah sebagai berikut:

| Parameter                  | Sebelum Rectification | Sesudah Rectification |
| -------------------------- | --------------------: | --------------------: |
| Rata-rata selisih vertikal |           4.01 piksel |          0.328 piksel |
| Selisih vertikal maksimum  |          11.41 piksel |          2.474 piksel |

Berdasarkan hasil tersebut, proses rectification berhasil mengurangi perbedaan posisi vertikal antara titik-titik yang bersesuaian pada citra kiri dan kanan. Hal ini menunjukkan bahwa penyelarasan citra stereo menjadi lebih baik setelah proses rectification.

## Catatan

1. Pastikan kamera kiri dan kanan memiliki resolusi yang sama.
2. Pastikan kedua kamera merekam video secara bersamaan.
3. Gunakan file kalibrasi yang sesuai dengan posisi dan konfigurasi kamera yang digunakan.
4. Jangan mengubah posisi kamera setelah kalibrasi tanpa melakukan kalibrasi ulang.
5. Pastikan pencahayaan objek cukup agar proses pencocokan stereo dapat berjalan dengan baik.
6. Hasil pengukuran kedalaman dapat dipengaruhi oleh kualitas kalibrasi, tekstur objek, pencahayaan, dan kualitas disparity map.

## Pengembangan Selanjutnya

Beberapa pengembangan yang dapat dilakukan pada sistem ini antara lain:

- Meningkatkan kestabilan hasil disparity.
- Mengoptimalkan parameter StereoSGBM.
- Meningkatkan akurasi pengukuran dimensi objek.
- Mengembangkan metode deteksi objek yang lebih stabil.
- Melakukan evaluasi akurasi pengukuran terhadap dimensi objek sebenarnya.

## Author

**Rasyha Syauqi**

Institut Teknologi Sepuluh Nopember (ITS)

Program Studi Teknik Komputer

Link Video : https://drive.google.com/drive/folders/1YhofslZmyHEZEiako2SojLrznFWeIuVZ?usp=sharing

Repository: [Project-2-Stereo-Camera](https://github.com/rasyhaa/Project-2-Stereo-Camera)
