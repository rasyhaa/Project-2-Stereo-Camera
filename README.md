# Stereo Camera Project

## Deskripsi Proyek

Proyek ini merupakan implementasi pengukuran dimensi subjek dan objek menggunakan metode **Stereo Vision** dengan dua kamera yang diposisikan berdampingan. Sistem memanfaatkan perbedaan posisi objek pada citra kamera kiri dan kanan (_disparity_) untuk memperkirakan kedalaman atau jarak objek terhadap kamera.

Pengolahan citra dilakukan menggunakan Python, OpenCV, dan NumPy. Sistem menerima input berupa video hasil perekaman dua kamera dan menghasilkan citra rectification, disparity map, depth heatmap, serta hasil pengukuran.

## Fitur

- Perekaman video secara bersamaan menggunakan kamera kiri dan kanan.
- Stereo camera calibration menggunakan parameter kalibrasi yang tersimpan dalam file YAML.
- Stereo rectification untuk menyelaraskan posisi epipolar kedua citra.
- Perhitungan disparity menggunakan algoritma Stereo Semi-Global Block Matching (StereoSGBM).
- Estimasi kedalaman berdasarkan focal length, baseline, dan disparity.
- Pengukuran tinggi subjek serta dimensi objek melalui pemilihan titik pada video.
- Ekspor hasil pengukuran ke dalam format CSV.

## Teknologi yang Digunakan

- Python
- OpenCV
- NumPy
- CSV

## Struktur Repository

```text
Project-2-Stereo-Camera/
│
├── videos/
│   ├── left_video_*.mp4
│   └── right_video_*.mp4
│
├── output/
│   ├── disparity/
│   ├── heatmap/
│   ├── measurement/
│   ├── rectified/
│   └── 3d_measurement/
│
├── check_videos.py
├── test_camera.py
├── record_stereo_video.py
├── stereo_calibration.yaml
├── stereo_rectification.py
├── stereo_disparity.py
├── stereo_measurement.py
├── stereo_3d_measurement_click.py
├── requirements.txt
└── README.md
```

### Penjelasan File

| File                             | Fungsi                                                                  |
| -------------------------------- | ----------------------------------------------------------------------- |
| `test_camera.py`                 | Menguji koneksi dan pembacaan kamera.                                   |
| `record_stereo_video.py`         | Merekam video dari kamera kiri dan kanan secara bersamaan.              |
| `check_videos.py`                | Memeriksa resolusi, FPS, jumlah frame, dan durasi video.                |
| `stereo_calibration.yaml`        | Menyimpan parameter intrinsic, extrinsic, dan hasil stereo calibration. |
| `stereo_rectification.py`        | Melakukan undistortion dan stereo rectification pada video.             |
| `stereo_disparity.py`            | Menghitung disparity map dan estimasi kedalaman.                        |
| `stereo_measurement.py`          | Melakukan pengukuran otomatis berbasis hasil stereo vision.             |
| `stereo_3d_measurement_click.py` | Melakukan pengukuran 3D dengan memilih titik secara manual pada video.  |

## Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/rasyhaa/Project-2-Stereo-Camera.git
cd Project-2-Stereo-Camera
```

### 2. Membuat Virtual Environment

```bash
python3 -m venv .venv
```

Aktifkan virtual environment:

**Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. Instalasi Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Alur Penggunaan Program

### 1. Pengujian Kamera

Sebelum melakukan perekaman, pastikan kedua kamera dapat terdeteksi.

```bash
python test_camera.py
```

### 2. Perekaman Video Stereo

Jalankan program perekaman:

```bash
python record_stereo_video.py
```

Kontrol program:

- `SPACE`: Memulai atau menghentikan perekaman.
- `Q`: Keluar dari program.

Video kamera kiri dan kanan akan tersimpan secara otomatis di folder `videos/` dengan timestamp yang sama.

### 3. Stereo Rectification

Pastikan pasangan video kiri dan kanan telah sesuai dengan konfigurasi pada `stereo_rectification.py`.

Jalankan:

```bash
python stereo_rectification.py
```

Hasil proses rectification disimpan dalam folder:

```text
output/rectified/
├── left_rectified.mp4
├── right_rectified.mp4
└── stereo_rectified.mp4
```

### 4. Disparity dan Depth Estimation

Jalankan:

```bash
python stereo_disparity.py
```

Program menghitung disparity antara citra kiri dan kanan menggunakan StereoSGBM. Nilai disparity digunakan untuk memperkirakan kedalaman berdasarkan hubungan:

\[
Z = \frac{f \times B}{d}
\]

Keterangan:

- \(Z\): Jarak objek terhadap kamera.
- \(f\): Focal length kamera dalam piksel.
- \(B\): Baseline atau jarak antara kedua kamera.
- \(d\): Disparity dalam piksel.

Hasil proses disimpan dalam:

```text
output/
├── disparity/
│   └── disparity.mp4
└── heatmap/
    └── depth_heatmap.mp4
```

### 5. Pengukuran 3D Menggunakan Pemilihan Titik

Untuk melakukan pengukuran tinggi subjek dan dimensi objek melalui pemilihan titik pada video, jalankan:

```bash
python stereo_3d_measurement_click.py
```

Program akan memilih pasangan video kiri dan kanan terbaru yang memiliki timestamp sama di folder `videos/`.

Kontrol program:

| Tombol     | Fungsi                                             |
| ---------- | -------------------------------------------------- |
| `SPACE`    | Play/Pause video                                   |
| `LEFT`     | Mundur satu frame ketika video dijeda              |
| `RIGHT`    | Maju satu frame ketika video dijeda                |
| `1`        | Memilih mode pengukuran tinggi                     |
| `2`        | Memilih mode pengukuran lebar                      |
| `3`        | Memilih mode pengukuran panjang                    |
| Klik mouse | Menentukan titik pengukuran pada panel kamera kiri |
| `U`        | Membatalkan titik terakhir                         |
| `C`        | Menghapus titik pengukuran                         |
| `E`        | Mengekspor hasil pengukuran ke CSV                 |
| `Q`        | Keluar dari program                                |

Pengukuran dilakukan dengan memilih dua titik pada bagian yang ingin diukur. Sistem memanfaatkan informasi disparity untuk memperoleh koordinat 3D dan menghitung jarak antara kedua titik dalam satuan sentimeter.

Hasil pengukuran disimpan dalam folder:

```text
output/3d_measurement/
```

## Parameter Kalibrasi

Parameter kalibrasi disimpan dalam file `stereo_calibration.yaml`, yang mencakup:

- Camera intrinsic matrix.
- Distortion coefficients.
- Rotation matrix.
- Translation vector.
- Rectification matrices.
- Projection matrices.
- Reprojection matrix (Q).
- Baseline dan ukuran citra kalibrasi.

Parameter kalibrasi yang digunakan pada proyek ini:

| Parameter                       |            Nilai |
| ------------------------------- | ---------------: |
| Resolusi kalibrasi              | 640 × 480 piksel |
| Focal length                    |    400.66 piksel |
| Baseline                        |         10.36 cm |
| Ukuran kotak chessboard         |           2.5 cm |
| Jumlah pasangan citra kalibrasi |               32 |

Parameter tersebut harus sesuai dengan konfigurasi kamera yang digunakan saat pengambilan data.

## Catatan Penggunaan

1. Pastikan kedua kamera berada pada posisi yang tetap dan tidak berubah setelah proses kalibrasi.
2. Gunakan resolusi video yang sama dengan resolusi kalibrasi.
3. Pastikan video kiri dan kanan merupakan pasangan rekaman dengan timestamp yang sama.
4. Untuk menjalankan `stereo_rectification.py`, sesuaikan nama file video pada bagian konfigurasi apabila menggunakan rekaman yang berbeda.
5. Pastikan subjek dan objek terlihat jelas pada kedua kamera.
6. Hasil estimasi kedalaman dan pengukuran dapat dipengaruhi oleh kualitas kalibrasi, pencahayaan, tekstur objek, serta ketepatan pemilihan titik.

## Output Proyek

Hasil pemrosesan proyek meliputi:

- Video stereo hasil perekaman.
- Video hasil stereo rectification.
- Disparity map.
- Depth heatmap.
- Video hasil pengukuran otomatis.
- Data pengukuran dalam format CSV.
- Hasil pengukuran 3D berdasarkan pemilihan titik.

## Author

**Stereo Camera Measurement Project**

GitHub: https://github.com/rasyhaa/Project-2-Stereo-Camera
