
import cv2
import os
from datetime import datetime

# ==================================================
# 1. CONFIGURATION
# ==================================================

LEFT_CAM_ID = 2
RIGHT_CAM_ID = 4    

WIDTH = 640
HEIGHT = 480
FPS = 30

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "videos")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================================================
# 2. OPEN TWO WEBCAMS
# ==================================================

left_cam = cv2.VideoCapture(LEFT_CAM_ID, cv2.CAP_V4L2)
right_cam = cv2.VideoCapture(RIGHT_CAM_ID, cv2.CAP_V4L2)

for cam in [left_cam, right_cam]:
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cam.set(cv2.CAP_PROP_FPS, FPS)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not left_cam.isOpened():
    raise RuntimeError("Webcam kiri gagal dibuka!")

if not right_cam.isOpened():
    raise RuntimeError("Webcam kanan gagal dibuka!")

print("Kedua webcam berhasil dibuka!")


# ==================================================
# 3. VIDEO WRITER
# ==================================================

left_writer = None
right_writer = None

recording = False

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# Nama file berdasarkan waktu perekaman
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

left_path = os.path.join(
    OUTPUT_DIR,
    f"left_video_{timestamp}.mp4"
)

right_path = os.path.join(
    OUTPUT_DIR,
    f"right_video_{timestamp}.mp4"
)


# ==================================================
# 4. MAIN LOOP
# ==================================================

print("\n===================================")
print("       STEREO VIDEO RECORDER")
print("===================================")
print("SPACE : Start / Stop Recording")
print("Q     : Exit")
print("===================================\n")

try:

    while True:

        # Ambil frame kedua kamera terlebih dahulu
        grabL = left_cam.grab()
        grabR = right_cam.grab()

        if not grabL or not grabR:
            print("Gagal mengambil frame!")
            break

        retL, frameL = left_cam.retrieve()
        retR, frameR = right_cam.retrieve()

        if not retL or not retR:
            print("Gagal membaca frame!")
            break

        # Pastikan resolusi sama
        frameL = cv2.resize(frameL, (WIDTH, HEIGHT))
        frameR = cv2.resize(frameR, (WIDTH, HEIGHT))

        # Buat tampilan stereo
        display = cv2.hconcat([frameL, frameR])

        # Informasi kamera
        cv2.putText(
            display,
            "LEFT CAMERA",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "RIGHT CAMERA",
            (WIDTH + 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Status recording
        if recording:

            left_writer.write(frameL)
            right_writer.write(frameR)

            cv2.circle(
                display,
                (WIDTH - 25, 30),
                8,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                display,
                "RECORDING",
                (10, HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        else:

            cv2.putText(
                display,
                "PREVIEW - PRESS SPACE TO RECORD",
                (10, HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        cv2.imshow("Stereo Camera Recorder", display)

        key = cv2.waitKey(1) & 0xFF

        # ==========================================
        # START / STOP RECORDING
        # ==========================================

        if key == ord(' '):

            if not recording:

                left_writer = cv2.VideoWriter(
                    left_path,
                    fourcc,
                    FPS,
                    (WIDTH, HEIGHT)
                )

                right_writer = cv2.VideoWriter(
                    right_path,
                    fourcc,
                    FPS,
                    (WIDTH, HEIGHT)
                )

                if not left_writer.isOpened() or not right_writer.isOpened():
                    raise RuntimeError("Gagal membuat file video!")

                recording = True

                print("\nRecording dimulai!")

                print("Left :", left_path)
                print("Right:", right_path)

            else:

                recording = False

                left_writer.release()
                right_writer.release()

                left_writer = None
                right_writer = None

                print("\nRecording selesai!")

        elif key == ord('q'):
            break

finally:

    # ==========================================
    # 5. RELEASE RESOURCES
    # ==========================================

    if left_writer is not None:
        left_writer.release()

    if right_writer is not None:
        right_writer.release()

    left_cam.release()
    right_cam.release()

    cv2.destroyAllWindows()

    print("\nStereo Camera Recorder selesai.")
