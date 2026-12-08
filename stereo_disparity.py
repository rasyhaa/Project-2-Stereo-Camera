
import cv2
import numpy as np
import os

# Konfigurasi video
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
NUM_DISPARITIES = 128  # kelipatan 16; jangan dinaikkan tanpa uji
BLOCK_SIZE = 7

# Batas visualisasi depth dalam cm
MIN_DEPTH_CM = 20
MAX_DEPTH_CM = 300

# Pengaturan preview
PREVIEW_DELAY = 33

# Membaca parameter kalibrasi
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
    baseline_cm = abs(float(P2[0, 3] / P2[0, 0]))

    print("\n========== PARAMETER STEREO ==========")
    print(f"Focal length : {focal_length:.4f} pixel")
    print(f"Baseline     : {baseline_cm:.4f} cm")
    print("======================================\n")

    return focal_length, baseline_cm


# Membuat stereo matcher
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


# Membuat video output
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
        disparity_writer.release()
        raise RuntimeError("Gagal membuat video heatmap!")

    return disparity_writer, heatmap_writer


# Menghitung depth
def calculate_depth(disparity, focal_length, baseline_cm):

    depth = np.zeros(disparity.shape, dtype=np.float32)

    # SGBM mengisi piksel tanpa pasangan dengan nilai sekitar
    # (MIN_DISPARITY - 1). Disparity yang terlalu dekat nol tidak stabil
    # untuk rumus Z=fB/d karena dapat menghasilkan depth sangat besar.
    valid = (
        np.isfinite(disparity) &
        (disparity > max(0.5, float(MIN_DISPARITY))) &
        (disparity < float(MIN_DISPARITY + NUM_DISPARITIES))
    )

    depth[valid] = (
        focal_length * baseline_cm
    ) / disparity[valid]

    return depth, valid


# Membuat visualisasi disparity
def create_disparity_visual(disparity, valid):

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

    disparity_color[~valid] = 0

    return disparity_color


# Membuat visualisasi depth heatmap
def create_depth_heatmap(depth, valid):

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

    return heatmap


# Menampilkan preview
def show_preview(disparity_color, heatmap):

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


# Proses video
def main():

    cap_left = None
    cap_right = None
    disparity_writer = None
    heatmap_writer = None

    frame_count = 0
    stopped_by_user = False

    print("\n====================================")
    print("       STEREO DISPARITY")
    print("====================================")

    try:

        focal_length, baseline_cm = load_calibration()

        if not os.path.exists(LEFT_VIDEO):
            raise FileNotFoundError(
                f"Video kiri tidak ditemukan: {LEFT_VIDEO}"
            )

        if not os.path.exists(RIGHT_VIDEO):
            raise FileNotFoundError(
                f"Video kanan tidak ditemukan: {RIGHT_VIDEO}"
            )

        cap_left = cv2.VideoCapture(LEFT_VIDEO)
        cap_right = cv2.VideoCapture(RIGHT_VIDEO)

        if not cap_left.isOpened():
            raise RuntimeError("Video kiri gagal dibuka!")

        if not cap_right.isOpened():
            raise RuntimeError("Video kanan gagal dibuka!")

        fps_left = cap_left.get(cv2.CAP_PROP_FPS)
        fps_right = cap_right.get(cv2.CAP_PROP_FPS)

        total_left = int(
            cap_left.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        total_right = int(
            cap_right.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps_left <= 0 or fps_right <= 0:
            raise RuntimeError("FPS video tidak valid!")

        if abs(fps_left - fps_right) > 0.01:
            raise RuntimeError("FPS kedua video berbeda!")

        if total_left <= 0 or total_right <= 0:
            raise RuntimeError("Jumlah frame video tidak valid!")

        total_frames = min(total_left, total_right)

        duration_left = total_left / fps_left
        duration_right = total_right / fps_right

        print(f"FPS video kiri  : {fps_left:.2f}")
        print(f"FPS video kanan : {fps_right:.2f}")
        print(f"Frame video kiri  : {total_left}")
        print(f"Frame video kanan : {total_right}")
        print(f"Durasi video kiri  : {duration_left:.2f} detik")
        print(f"Durasi video kanan : {duration_right:.2f} detik")
        print(f"Frame yang diproses: {total_frames}")

        if total_left != total_right:
            print(
                "PERINGATAN: Jumlah frame berbeda. "
                "Pemrosesan menggunakan jumlah frame minimum."
            )

        if abs(fps_left - 30.0) > 0.1:
            print("PERINGATAN: FPS sumber bukan 30 FPS.")

        matcher = create_stereo_matcher()

        # CLAHE membantu meningkatkan kontras lokal pada area yang teksturnya lemah.
        # Dipakai identik pada kedua kamera agar karakteristik citra tetap sebanding.
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        disparity_writer, heatmap_writer = create_writers(
            fps_left
        )

        print("\nPemrosesan dimulai...")
        print("Tekan Q untuk menghentikan proses.\n")

        while frame_count < total_frames:

            ret_left, frame_left = cap_left.read()
            ret_right, frame_right = cap_right.read()

            if not ret_left or not ret_right:

                print("\nPembacaan frame terhenti.")
                print(f"Frame terakhir: {frame_count}")
                print(f"Status video kiri : {ret_left}")
                print(f"Status video kanan: {ret_right}")

                break

            if frame_left.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(
                    "Resolusi video kiri tidak sesuai!"
                )

            if frame_right.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(
                    "Resolusi video kanan tidak sesuai!"
                )

            # Konversi citra menjadi grayscale
            gray_left = cv2.cvtColor(
                frame_left,
                cv2.COLOR_BGR2GRAY
            )

            gray_right = cv2.cvtColor(
                frame_right,
                cv2.COLOR_BGR2GRAY
            )

            # Peningkatan kontras lokal; parameter sama untuk kiri dan kanan.
            gray_left = clahe.apply(gray_left)
            gray_right = clahe.apply(gray_right)

            # Menghitung disparity dalam fixed-point (skala 16 dari OpenCV).
            disparity_raw = matcher.compute(
                gray_left,
                gray_right
            )

            # Hilangkan speckle kecil pada disparity fixed-point.
            # Nilai invalid bawaan SGBM tetap dipertahankan sebagai invalid.
            cv2.filterSpeckles(
                disparity_raw,
                newVal=(MIN_DISPARITY - 1) * 16,
                maxSpeckleSize=80,
                maxDiff=2 * 16
            )

            disparity = disparity_raw.astype(np.float32) / 16.0

            # Menghitung depth
            depth, valid = calculate_depth(
                disparity,
                focal_length,
                baseline_cm
            )

            # Statistik kualitas disparity untuk diagnosis.
            valid_ratio = 100.0 * float(np.count_nonzero(valid)) / valid.size
            if np.any(valid):
                median_disp = float(np.median(disparity[valid]))
                median_depth_valid = focal_length * baseline_cm / median_disp
            else:
                median_disp = 0.0
                median_depth_valid = 0.0

            if frame_count % 30 == 0:
                print(
                    f"[FRAME {frame_count}] valid={valid_ratio:.1f}% | "
                    f"median disparity={median_disp:.2f}px | "
                    f"depth dari median disparity={median_depth_valid:.1f}cm"
                )

            # Membuat visualisasi
            disparity_color = create_disparity_visual(
                disparity,
                valid
            )

            heatmap = create_depth_heatmap(
                depth,
                valid
            )

            # Menyimpan hasil
            disparity_writer.write(disparity_color)
            heatmap_writer.write(heatmap)

            # Menampilkan preview
            show_preview(
                disparity_color,
                heatmap
            )

            frame_count += 1

            if frame_count % 30 == 0 or frame_count == total_frames:

                progress = (
                    frame_count / total_frames
                ) * 100

                print(
                    f"Progress: {frame_count}/{total_frames} "
                    f"({progress:.1f}%)"
                )

            key = cv2.waitKey(PREVIEW_DELAY) & 0xFF

            if key == ord("q"):
                print("\nProses dihentikan pengguna.")
                stopped_by_user = True
                break

        if frame_count == total_frames:
            print("\nSemua frame berhasil diproses.")

    finally:

        if cap_left is not None:
            cap_left.release()

        if cap_right is not None:
            cap_right.release()

        if disparity_writer is not None:
            disparity_writer.release()

        if heatmap_writer is not None:
            heatmap_writer.release()

        cv2.destroyAllWindows()

    print("\n====================================")
    print("       DISPARITY SELESAI")
    print("====================================")
    print(f"Frame diproses : {frame_count}")
    print(f"Disparity      : {DISPARITY_OUTPUT}")
    print(f"Depth heatmap  : {HEATMAP_OUTPUT}")

    if stopped_by_user:
        print("Status         : Dihentikan pengguna")
    elif frame_count == total_frames:
        print("Status         : Selesai")
    else:
        print("Status         : Berhenti sebelum semua frame selesai")

    print("====================================")


# Program utama
if __name__ == "__main__":
    main()
