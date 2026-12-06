
import cv2
import numpy as np
import os

# ==================================================
# 1. KONFIGURASI
# ==================================================

LEFT_VIDEO = "output/rectified/left_rectified.mp4"
RIGHT_VIDEO = "output/rectified/right_rectified.mp4"
CALIBRATION_FILE = "stereo_calibration.yaml"

DISPARITY_DIR = "output/disparity"
HEATMAP_DIR = "output/heatmap"

DISPARITY_OUTPUT = os.path.join(DISPARITY_DIR, "disparity.mp4")
HEATMAP_OUTPUT = os.path.join(HEATMAP_DIR, "depth_heatmap.mp4")

WIDTH = 640
HEIGHT = 480

# Parameter StereoSGBM
MIN_DISPARITY = 0
NUM_DISPARITIES = 128  # Harus kelipatan 16
BLOCK_SIZE = 5

# Batas visualisasi depth (cm)
MIN_DEPTH_CM = 20
MAX_DEPTH_CM = 300


# ==================================================
# 2. MEMBACA PARAMETER KALIBRASI
# ==================================================

def load_calibration():

    fs = cv2.FileStorage(
        CALIBRATION_FILE,
        cv2.FILE_STORAGE_READ
    )

    if not fs.isOpened():
        raise RuntimeError("File kalibrasi gagal dibuka!")

    P1 = fs.getNode("P1").mat()
    P2 = fs.getNode("P2").mat()

    fs.release()

    if P1 is None or P2 is None:
        raise RuntimeError("P1 atau P2 tidak ditemukan!")

    focal_length = float(P1[0, 0])

    # Baseline diperoleh dari translasi proyeksi kamera kanan
    baseline_cm = abs(float(P2[0, 3] / P2[0, 0]))

    print("\n========== PARAMETER STEREO ==========")
    print(f"Focal length : {focal_length:.4f} pixel")
    print(f"Baseline     : {baseline_cm:.4f} cm")
    print("======================================\n")

    return focal_length, baseline_cm


# ==================================================
# 3. MEMBUAT STEREO MATCHER
# ==================================================

def create_stereo_matcher():

    stereo = cv2.StereoSGBM_create(
        minDisparity=MIN_DISPARITY,
        numDisparities=NUM_DISPARITIES,
        blockSize=BLOCK_SIZE,

        P1=8 * BLOCK_SIZE**2,
        P2=32 * BLOCK_SIZE**2,

        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,

        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    return stereo


# ==================================================
# 4. MEMBUAT VIDEO OUTPUT
# ==================================================

def create_writers(fps):

    os.makedirs(DISPARITY_DIR, exist_ok=True)
    os.makedirs(HEATMAP_DIR, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    disparity_writer = cv2.VideoWriter(
        DISPARITY_OUTPUT,
        fourcc,
        fps,
        (WIDTH, HEIGHT),
        isColor=True
    )

    heatmap_writer = cv2.VideoWriter(
        HEATMAP_OUTPUT,
        fourcc,
        fps,
        (WIDTH, HEIGHT),
        isColor=True
    )

    if not disparity_writer.isOpened():
        raise RuntimeError("Gagal membuat video disparity!")

    if not heatmap_writer.isOpened():
        raise RuntimeError("Gagal membuat video heatmap!")

    return disparity_writer, heatmap_writer


# ==================================================
# 5. MENGHITUNG DEPTH
# ==================================================

def calculate_depth(disparity, focal_length, baseline_cm):

    depth = np.zeros(disparity.shape, dtype=np.float32)

    # Hanya disparity positif dan valid yang digunakan
    valid = (
        np.isfinite(disparity) &
        (disparity > 0)
    )

    depth[valid] = (
        focal_length * baseline_cm
    ) / disparity[valid]

    return depth, valid


# ==================================================
# 6. PROSES VIDEO
# ==================================================

def main():

    print("\n====================================")
    print("       STEREO DISPARITY")
    print("====================================")

    focal_length, baseline_cm = load_calibration()

    cap_left = cv2.VideoCapture(LEFT_VIDEO)
    cap_right = cv2.VideoCapture(RIGHT_VIDEO)

    if not cap_left.isOpened():
        raise RuntimeError("Video kiri gagal dibuka!")

    if not cap_right.isOpened():
        raise RuntimeError("Video kanan gagal dibuka!")

    fps_left = cap_left.get(cv2.CAP_PROP_FPS)
    fps_right = cap_right.get(cv2.CAP_PROP_FPS)

    total_left = int(cap_left.get(cv2.CAP_PROP_FRAME_COUNT))
    total_right = int(cap_right.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps_left <= 0 or fps_right <= 0:
        raise RuntimeError("FPS video tidak valid!")

    if abs(fps_left - fps_right) > 0.01:
        raise RuntimeError("FPS kedua video berbeda!")

    if total_left != total_right:
        raise RuntimeError("Jumlah frame kedua video berbeda!")

    if abs(fps_left - 30.0) > 0.1:
        print("PERINGATAN: FPS video bukan 30 FPS.")

    print(f"FPS          : {fps_left}")
    print(f"Total frames : {total_left}")

    matcher = create_stereo_matcher()

    disparity_writer, heatmap_writer = create_writers(fps_left)

    frame_count = 0

    try:

        while True:

            ret_left, frame_left = cap_left.read()
            ret_right, frame_right = cap_right.read()

            if not ret_left or not ret_right:
                break

            if frame_left.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError("Resolusi video kiri tidak sesuai!")

            if frame_right.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError("Resolusi video kanan tidak sesuai!")

            # Konversi citra menjadi grayscale
            gray_left = cv2.cvtColor(
                frame_left,
                cv2.COLOR_BGR2GRAY
            )

            gray_right = cv2.cvtColor(
                frame_right,
                cv2.COLOR_BGR2GRAY
            )

            # ------------------------------------------
            # DISPARITY
            # ------------------------------------------

            disparity_raw = matcher.compute(
                gray_left,
                gray_right
            )

            # Hasil StereoSGBM memiliki skala fixed-point 16
            disparity = disparity_raw.astype(
                np.float32
            ) / 16.0

            # ------------------------------------------
            # DEPTH ESTIMATION
            # ------------------------------------------

            depth, valid = calculate_depth(
                disparity,
                focal_length,
                baseline_cm
            )

            # ------------------------------------------
            # VISUALISASI DISPARITY
            # ------------------------------------------

            disparity_visual = np.zeros(
                (HEIGHT, WIDTH),
                dtype=np.uint8
            )

            disparity_visual[valid] = np.clip(
                disparity[valid] * 255.0 / NUM_DISPARITIES,
                0,
                255
            ).astype(np.uint8)

            disparity_color = cv2.applyColorMap(
                disparity_visual,
                cv2.COLORMAP_JET
            )

            # Tandai area disparity tidak valid
            disparity_color[~valid] = 0

            # ------------------------------------------
            # VISUALISASI DEPTH HEATMAP
            # ------------------------------------------

            depth_visual = np.zeros(
                (HEIGHT, WIDTH),
                dtype=np.uint8
            )

            depth_in_range = (
                valid &
                (depth >= MIN_DEPTH_CM) &
                (depth <= MAX_DEPTH_CM)
            )

            depth_visual[depth_in_range] = np.clip(
                (MAX_DEPTH_CM - depth[depth_in_range]) /
                (MAX_DEPTH_CM - MIN_DEPTH_CM) * 255,
                0,
                255
            ).astype(np.uint8)

            heatmap = cv2.applyColorMap(
                depth_visual,
                cv2.COLORMAP_JET
            )

            heatmap[~depth_in_range] = 0

            # ------------------------------------------
            # INFORMASI DEPTH
            # ------------------------------------------

            if np.any(depth_in_range):

                median_depth = np.median(
                    depth[depth_in_range]
                )

                info = f"Median depth: {median_depth:.1f} cm"

            else:

                info = "No valid depth"

            cv2.putText(
                heatmap,
                info,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # ------------------------------------------
            # SIMPAN VIDEO
            # ------------------------------------------

            disparity_writer.write(disparity_color)
            heatmap_writer.write(heatmap)

            # ------------------------------------------
            # TAMPILKAN PREVIEW
            # ------------------------------------------

            preview = cv2.hconcat([
                disparity_color,
                heatmap
            ])

            cv2.putText(
                preview,
                "DISPARITY",
                (15, 465),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                preview,
                "DEPTH HEATMAP",
                (WIDTH + 15, 465),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Stereo Disparity and Depth",
                preview
            )

            frame_count += 1

            if frame_count % 30 == 0:

                progress = frame_count / total_left * 100

                print(
                    f"Progress: {frame_count}/{total_left} "
                    f"({progress:.1f}%)"
                )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Proses dihentikan pengguna.")
                break

    finally:

        cap_left.release()
        cap_right.release()

        disparity_writer.release()
        heatmap_writer.release()

        cv2.destroyAllWindows()

    print("\n====================================")
    print("       DISPARITY SELESAI")
    print("====================================")
    print(f"Frame diproses : {frame_count}")
    print(f"Disparity      : {DISPARITY_OUTPUT}")
    print(f"Depth heatmap  : {HEATMAP_OUTPUT}")
    print("====================================")


# ==================================================
# 7. PROGRAM UTAMA
# ==================================================

if __name__ == "__main__":
    main()
