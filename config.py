"""Konfigurasi bersama semua skrip. Satuan panjang dalam cm."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ kamera
# macOS: urutan index ikut Unique ID yang tergantung port USB, jadi jangan pindah port.
# 0 = EMEET kiri, 1 = EMEET kanan. Cek: python tools/cek_kamera.py
# Linux: bisa index atau path /dev/v4l/by-path/...-video-index0
LEFT_CAM = 0    # kiri dari sudut pandang kamera
RIGHT_CAM = 1
FRAME_W = 640
FRAME_H = 480
FPS = 30
# autofocus harus mati, kalau fokus berubah kalibrasinya tidak berlaku lagi
DISABLE_AUTOFOCUS = True
# fokus manual (None = biarkan), samakan saat kalibrasi dan rekam
FOCUS_VALUE = None

# --------------------------------------------------------------- chessboard
# jumlah sudut dalam (kolom, baris), papan 9x7 kotak -> 8x6
PATTERN_SIZE = (8, 6)
# sisi kotak (cm), ukur pakai penggaris setelah dicetak. salah di sini = semua hasil ikut salah
SQUARE_SIZE_CM = 2.5

# ------------------------------------------------------------------- path
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CALIB_FILE = os.path.join(BASE_DIR, "result", "stereo_calibration.yaml")
OBJECT_COLOR_FILE = os.path.join(BASE_DIR, "result", "warna_objek.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "hasil")
VIDEO_DIR = os.path.join(BASE_DIR, "video")
GROUND_TRUTH_FILE = os.path.join(BASE_DIR, "ground_truth.json")

# --------------------------------------------------------------- kalibrasi
FIX_K3 = True            # k3 = 0 biar distorsi tidak overfit
OUTLIER_RMS_PX = 1.0     # pasangan dengan error reproyeksi di atas ini dibuang
RECTIFY_ALPHA = 1        # 1 = full view (ada tepi hitam), 0 = crop (bisa motong kepala/kaki)
EXPECTED_BASELINE_CM = 10.0   # baseline hasil ukur penggaris, buat cek kalibrasi

# --------------------------------------------------------------- disparity
MIN_DISTANCE_CM = 100    # jarak terdekat benda, nentuin numDisparities
SGBM_BLOCK_SIZE = 5

# -------------------------------------------------------------- pengukuran
BACKGROUND_SECONDS = 2.0     # detik awal video yang masih kosong (tanpa orang)
DEPTH_GATE_CM = 80           # foreground yang jaraknya beda > ini dari subjek dibuang
MIN_PERSON_AREA_FRAC = 0.02  # luas minimum subjek (fraksi luas gambar)
MIN_OBJECT_AREA_PX = 150     # luas minimum objek (px)
