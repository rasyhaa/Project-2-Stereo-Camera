
import cv2
import numpy as np
import os

# KONFIGURASI

LEFT_VIDEO = "videos/left_video_20261206_005832.mp4"
RIGHT_VIDEO = "videos/right_video_20261206_005832.mp4"

CALIBRATION_FILE = "stereo_calibration.yaml"

OUTPUT_DIR = "output/rectified"

LEFT_OUTPUT = os.path.join(OUTPUT_DIR, "left_rectified.mp4")
RIGHT_OUTPUT = os.path.join(OUTPUT_DIR, "right_rectified.mp4")
STEREO_OUTPUT = os.path.join(OUTPUT_DIR, "stereo_rectified.mp4")

WIDTH = 640
HEIGHT = 480

# Pengaturan kecepatan preview
PREVIEW_FPS = 15

# Jarak antar garis epipolar
EPIPOLAR_SPACING = 40



# MEMBACA PARAMETER KALIBRASI

def load_calibration(filename):

    fs = cv2.FileStorage(filename, cv2.FILE_STORAGE_READ)

    if not fs.isOpened():
        raise RuntimeError("File kalibrasi gagal dibuka!")

    K1 = fs.getNode("mtx_left").mat()
    D1 = fs.getNode("dist_left").mat()

    K2 = fs.getNode("mtx_right").mat()
    D2 = fs.getNode("dist_right").mat()

    R1 = fs.getNode("R1").mat()
    R2 = fs.getNode("R2").mat()

    P1 = fs.getNode("P1").mat()
    P2 = fs.getNode("P2").mat()

    image_size = fs.getNode("image_size").mat()

    fs.release()

    parameters = [K1, D1, K2, D2, R1, R2, P1, P2]

    if any(parameter is None for parameter in parameters):
        raise RuntimeError("Parameter kalibrasi tidak lengkap!")

    if image_size is None or image_size.size < 2:
        raise RuntimeError("Parameter image_size tidak ditemukan!")

    calibration_width = int(image_size[0][0])
    calibration_height = int(image_size[1][0])

    if (calibration_width, calibration_height) != (WIDTH, HEIGHT):
        raise RuntimeError(
            f"Resolusi kalibrasi {calibration_width}x{calibration_height} "
            f"tidak sesuai dengan konfigurasi {WIDTH}x{HEIGHT}!"
        )

    print("\n========== CALIBRATION INFO ==========")
    print(f"Image size : {calibration_width} x {calibration_height}")

    print("\nLeft camera intrinsic matrix:")
    print(K1)

    print("\nRight camera intrinsic matrix:")
    print(K2)

    print("\n======================================\n")

    return K1, D1, K2, D2, R1, R2, P1, P2

# 3. MEMBUAT RECTIFICATION MAP

def create_rectification_maps(K1, D1, K2, D2, R1, R2, P1, P2):

    image_size = (WIDTH, HEIGHT)

    map_left_x, map_left_y = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1,
        image_size,
        cv2.CV_32FC1
    )

    map_right_x, map_right_y = cv2.initUndistortRectifyMap(
        K2, D2, R2, P2,
        image_size,
        cv2.CV_32FC1
    )

    return map_left_x, map_left_y, map_right_x, map_right_y

# MEMBUKA VIDEO

def open_videos():

    cap_left = cv2.VideoCapture(LEFT_VIDEO)
    cap_right = cv2.VideoCapture(RIGHT_VIDEO)

    if not cap_left.isOpened():
        raise RuntimeError("Video kamera kiri gagal dibuka!")

    if not cap_right.isOpened():
        cap_left.release()
        raise RuntimeError("Video kamera kanan gagal dibuka!")

    left_frames = int(cap_left.get(cv2.CAP_PROP_FRAME_COUNT))
    right_frames = int(cap_right.get(cv2.CAP_PROP_FRAME_COUNT))

    left_fps = cap_left.get(cv2.CAP_PROP_FPS)
    right_fps = cap_right.get(cv2.CAP_PROP_FPS)

    print("========== VIDEO INFO ==========")
    print(f"Left frames  : {left_frames}")
    print(f"Right frames : {right_frames}")
    print(f"Left FPS     : {left_fps}")
    print(f"Right FPS    : {right_fps}")
    print("================================\n")

    if left_fps <= 0 or right_fps <= 0:
        cap_left.release()
        cap_right.release()
        raise RuntimeError("FPS video tidak valid!")

    if abs(left_fps - right_fps) > 0.01:
        cap_left.release()
        cap_right.release()
        raise RuntimeError("FPS kedua video berbeda!")

    if left_frames <= 0 or right_frames <= 0:
        cap_left.release()
        cap_right.release()
        raise RuntimeError("Jumlah frame video tidak valid!")

    return (
        cap_left,
        cap_right,
        min(left_frames, right_frames),
        left_fps
    )

# MEMBUAT VIDEO OUTPUT

def create_video_writers(fps):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer_left = cv2.VideoWriter(
        LEFT_OUTPUT,
        fourcc,
        fps,
        (WIDTH, HEIGHT)
    )

    writer_right = cv2.VideoWriter(
        RIGHT_OUTPUT,
        fourcc,
        fps,
        (WIDTH, HEIGHT)
    )

    writer_stereo = cv2.VideoWriter(
        STEREO_OUTPUT,
        fourcc,
        fps,
        (WIDTH * 2, HEIGHT)
    )

    writers = [writer_left, writer_right, writer_stereo]

    if not all(writer.isOpened() for writer in writers):
        for writer in writers:
            writer.release()

        raise RuntimeError("VideoWriter gagal dibuat!")

    return writer_left, writer_right, writer_stereo


# MENAMPILKAN GARIS EPIPOLAR

def draw_epipolar_lines(stereo_view):

    for y in range(0, HEIGHT, EPIPOLAR_SPACING):

        cv2.line(
            stereo_view,
            (0, y),
            (WIDTH * 2, y),
            (0, 255, 0),
            1
        )

    return stereo_view

# PROSES STEREO RECTIFICATION

def main():

    print("\n====================================")
    print("       STEREO RECTIFICATION")
    print("====================================")

    cap_left = None
    cap_right = None

    writer_left = None
    writer_right = None
    writer_stereo = None

    frame_count = 0

    try:

        # Membaca parameter kalibrasi
        calibration = load_calibration(CALIBRATION_FILE)

        K1, D1, K2, D2, R1, R2, P1, P2 = calibration

        # Membuat rectification map
        maps = create_rectification_maps(
            K1, D1, K2, D2, R1, R2, P1, P2
        )

        map_left_x, map_left_y, map_right_x, map_right_y = maps

        # Membuka kedua video
        cap_left, cap_right, total_frames, fps = open_videos()

        # Membuat video output
        writer_left, writer_right, writer_stereo = create_video_writers(fps)

        # Menghitung jeda preview
        preview_delay = max(1, int(1000 / PREVIEW_FPS))

        print("====================================")
        print(f"Input FPS       : {fps:.2f}")
        print(f"Preview FPS     : {PREVIEW_FPS}")
        print(f"Preview delay   : {preview_delay} ms")
        print(f"Total frames    : {total_frames}")
        print("====================================\n")

        print("Memulai proses rectification...")
        print("Tekan Q untuk menghentikan proses.\n")

        while frame_count < total_frames:

            ret_left, frame_left = cap_left.read()
            ret_right, frame_right = cap_right.read()

            if not ret_left or not ret_right:
                print("Frame tidak tersedia. Proses dihentikan.")
                break

            # Memastikan resolusi sesuai kalibrasi
            if frame_left.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(
                    "Resolusi video kiri tidak sesuai kalibrasi!"
                )

            if frame_right.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(
                    "Resolusi video kanan tidak sesuai kalibrasi!"
                )

            # STEREO RECTIFICATION
            
            rect_left = cv2.remap(
                frame_left,
                map_left_x,
                map_left_y,
                interpolation=cv2.INTER_LINEAR
            )

            rect_right = cv2.remap(
                frame_right,
                map_right_x,
                map_right_y,
                interpolation=cv2.INTER_LINEAR
            )

            # MENYIMPAN VIDEO KIRI DAN KANAN
            

            writer_left.write(rect_left)
            writer_right.write(rect_right)

            # MENGGABUNGKAN VIDEO
        
            stereo_view = cv2.hconcat([
                rect_left,
                rect_right
            ])

            # Menambahkan garis epipolar
            stereo_view = draw_epipolar_lines(stereo_view)

            # Informasi frame
            cv2.putText(
                stereo_view,
                f"Frame: {frame_count + 1}/{total_frames}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # Menyimpan video stereo
            writer_stereo.write(stereo_view)

            # PREVIEW

            cv2.imshow(
                "Stereo Rectification - Left | Right",
                stereo_view
            )

            # Mengatur kecepatan preview
            key = cv2.waitKey(preview_delay) & 0xFF

            frame_count += 1

            # Menampilkan progress
            if frame_count % 30 == 0 or frame_count == total_frames:

                progress = frame_count / total_frames * 100

                print(
                    f"Progress: {frame_count}/{total_frames} "
                    f"({progress:.1f}%)"
                )

            if key == ord("q"):
                print("\nProses dihentikan oleh pengguna.")
                break

    finally:

        # Melepaskan seluruh resource
        if cap_left is not None:
            cap_left.release()

        if cap_right is not None:
            cap_right.release()

        if writer_left is not None:
            writer_left.release()

        if writer_right is not None:
            writer_right.release()

        if writer_stereo is not None:
            writer_stereo.release()

        cv2.destroyAllWindows()

    # INFORMASI OUTPUT
    
    print("\n====================================")
    print("RECTIFICATION SELESAI")
    print("====================================")
    print(f"Frame diproses : {frame_count}")
    print(f"Video kiri     : {LEFT_OUTPUT}")
    print(f"Video kanan    : {RIGHT_OUTPUT}")
    print(f"Video stereo   : {STEREO_OUTPUT}")
    print("====================================")

# PROGRAM UTAMA

if __name__ == "__main__":
    main()
