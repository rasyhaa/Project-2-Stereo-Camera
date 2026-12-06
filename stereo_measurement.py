
import cv2
import numpy as np
import os
import csv

# ==========================================
# CONFIGURATION
# ==========================================

LEFT_VIDEO = "output/rectified/left_rectified.mp4"
RIGHT_VIDEO = "output/rectified/right_rectified.mp4"
CALIBRATION_FILE = "stereo_calibration.yaml"

OUTPUT_DIR = "output/measurement"
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "automatic_measurement.mp4")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "automatic_measurement.csv")

MIN_DEPTH = 20
MAX_DEPTH = 300

MIN_DISPARITY = 0
NUM_DISPARITIES = 128
BLOCK_SIZE = 5


# ==========================================
# LOAD CALIBRATION
# ==========================================

def load_calibration():
    fs = cv2.FileStorage(
        CALIBRATION_FILE,
        cv2.FILE_STORAGE_READ
    )

    if not fs.isOpened():
        raise RuntimeError("File kalibrasi tidak ditemukan!")

    P1 = fs.getNode("P1").mat()
    P2 = fs.getNode("P2").mat()
    fs.release()

    focal = float(P1[0, 0])
    baseline = abs(float(P2[0, 3] / P2[0, 0]))

    print("========== CALIBRATION ==========")
    print(f"Focal length : {focal:.2f} px")
    print(f"Baseline     : {baseline:.2f} cm")
    print("=================================")

    return focal, baseline


# ==========================================
# STEREO MATCHER
# ==========================================

def create_matcher():
    return cv2.StereoSGBM_create(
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


# ==========================================
# HUMAN DETECTOR - HOG
# ==========================================

def create_human_detector():
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(
        cv2.HOGDescriptor_getDefaultPeopleDetector()
    )
    return hog


def detect_human(frame, hog):
    boxes, weights = hog.detectMultiScale(
        frame,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05
    )

    if len(boxes) == 0:
        return None

    # Pilih deteksi manusia dengan area terbesar
    best_box = max(
        boxes,
        key=lambda b: b[2] * b[3]
    )

    x, y, w, h = map(int, best_box)

    return x, y, w, h


# ==========================================
# RECTANGULAR OBJECT DETECTOR
# ==========================================

def detect_rectangular_object(frame, person_box):
    x, y, w, h = person_box

    # Batasi pencarian pada area tubuh
    # dengan sedikit margin
    x1 = max(0, x)
    y1 = max(0, y + int(h * 0.20))
    x2 = min(frame.shape[1], x + w)
    y2 = min(frame.shape[0], y + int(h * 0.85))

    region = frame[y1:y2, x1:x2]

    if region.size == 0:
        return None

    gray = cv2.cvtColor(
        region,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    edges = cv2.Canny(
        blurred, 40, 120
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        # Abaikan kontur terlalu kecil/besar
        if area < 400:
            continue

        if area > (w * h * 0.35):
            continue

        perimeter = cv2.arcLength(
            contour, True
        )

        approx = cv2.approxPolyDP(
            contour,
            0.025 * perimeter,
            True
        )

        # Cari bentuk persegi/persegi panjang
        if len(approx) != 4:
            continue

        if not cv2.isContourConvex(approx):
            continue

        bx, by, bw, bh = cv2.boundingRect(
            approx
        )

        if bw < 15 or bh < 15:
            continue

        # Hindari kandidat yang terlalu tipis
        ratio = bw / float(bh)

        if ratio < 0.35 or ratio > 2.8:
            continue

        candidates.append(
            (area, bx + x1, by + y1, bw, bh)
        )

    if not candidates:
        return None

    # Ambil kandidat persegi terbesar
    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    _, ox, oy, ow, oh = candidates[0]

    return int(ox), int(oy), int(ow), int(oh)


# ==========================================
# DEPTH ESTIMATION
# ==========================================

def estimate_depth(disparity, box, focal, baseline):
    x, y, w, h = box

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(disparity.shape[1], x + w)
    y2 = min(disparity.shape[0], y + h)

    roi = disparity[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    valid = roi[
        np.isfinite(roi) & (roi > 0)
    ]

    if len(valid) < 20:
        return None

    median_disparity = float(
        np.median(valid)
    )

    if median_disparity <= 0:
        return None

    depth = (
        focal * baseline
    ) / median_disparity

    if not MIN_DEPTH <= depth <= MAX_DEPTH:
        return None

    return depth, median_disparity


# ==========================================
# MEASUREMENT
# ==========================================

def calculate_dimensions(box, depth, focal):
    x, y, w, h = box

    width_cm = (w * depth) / focal
    height_cm = (h * depth) / focal

    return width_cm, height_cm


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    focal, baseline = load_calibration()

    matcher = create_matcher()
    hog = create_human_detector()

    left = cv2.VideoCapture(LEFT_VIDEO)
    right = cv2.VideoCapture(RIGHT_VIDEO)

    if not left.isOpened() or not right.isOpened():
        raise RuntimeError(
            "Video rectified gagal dibuka!"
        )

    fps = left.get(cv2.CAP_PROP_FPS)

    width = int(
        left.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        left.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    csv_file = open(
        OUTPUT_CSV,
        "w",
        newline=""
    )

    csv_writer = csv.writer(csv_file)

    csv_writer.writerow([
        "Frame",
        "Human_Disparity_px",
        "Human_Distance_cm",
        "Human_Height_cm",
        "Object_Disparity_px",
        "Object_Distance_cm",
        "Object_Width_cm",
        "Object_Height_cm"
    ])

    frame_number = 0

    print("\nAutomatic Stereo Measurement started.")
    print("Tekan Q untuk menghentikan program.\n")

    try:
        while True:

            ret_l, frame_l = left.read()
            ret_r, frame_r = right.read()

            if not ret_l or not ret_r:
                break

            gray_l = cv2.cvtColor(
                frame_l,
                cv2.COLOR_BGR2GRAY
            )

            gray_r = cv2.cvtColor(
                frame_r,
                cv2.COLOR_BGR2GRAY
            )

            disparity_raw = matcher.compute(
                gray_l,
                gray_r
            )

            disparity = (
                disparity_raw.astype(np.float32) / 16.0
            )

            result = frame_l.copy()

            human_data = None
            object_data = None

            # ----------------------------------
            # HUMAN DETECTION
            # ----------------------------------

            human_box = detect_human(
                frame_l,
                hog
            )

            if human_box is not None:

                hx, hy, hw, hh = human_box

                cv2.rectangle(
                    result,
                    (hx, hy),
                    (hx + hw, hy + hh),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    result,
                    "HUMAN",
                    (hx, max(20, hy - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                human_depth = estimate_depth(
                    disparity,
                    human_box,
                    focal,
                    baseline
                )

                if human_depth is not None:

                    human_distance, human_disp = human_depth

                    _, human_height = calculate_dimensions(
                        human_box,
                        human_distance,
                        focal
                    )

                    human_data = (
                        human_disp,
                        human_distance,
                        human_height
                    )

                    cv2.putText(
                        result,
                        f"Height: {human_height:.1f} cm",
                        (hx, min(height - 10, hy + hh + 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        result,
                        f"Distance: {human_distance:.1f} cm",
                        (hx, min(height - 10, hy + hh + 50)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                # ------------------------------
                # OBJECT DETECTION
                # ------------------------------

                object_box = detect_rectangular_object(
                    frame_l,
                    human_box
                )

                if object_box is not None:

                    ox, oy, ow, oh = object_box

                    cv2.rectangle(
                        result,
                        (ox, oy),
                        (ox + ow, oy + oh),
                        (255, 0, 0),
                        2
                    )

                    cv2.putText(
                        result,
                        "OBJECT CANDIDATE",
                        (ox, max(20, oy - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 0),
                        2
                    )

                    object_depth = estimate_depth(
                        disparity,
                        object_box,
                        focal,
                        baseline
                    )

                    if object_depth is not None:

                        obj_distance, obj_disp = object_depth

                        obj_width, obj_height = calculate_dimensions(
                            object_box,
                            obj_distance,
                            focal
                        )

                        object_data = (
                            obj_disp,
                            obj_distance,
                            obj_width,
                            obj_height
                        )

                        cv2.putText(
                            result,
                            f"W: {obj_width:.1f} cm H: {obj_height:.1f} cm",
                            (ox, min(height - 10, oy + oh + 22)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 0, 0),
                            2
                        )

            # ----------------------------------
            # CSV DATA
            # ----------------------------------

            human_values = (
                human_data if human_data is not None
                else [None, None, None]
            )

            object_values = (
                object_data if object_data is not None
                else [None, None, None, None]
            )

            csv_writer.writerow(
                [frame_number]
                + list(human_values)
                + list(object_values)
            )

            # ----------------------------------
            # OUTPUT
            # ----------------------------------

            cv2.imshow(
                "Automatic Stereo Measurement",
                result
            )

            writer.write(result)

            frame_number += 1

            if frame_number % 30 == 0:
                print(
                    f"Processing frame: {frame_number}",
                    end="\r"
                )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        left.release()
        right.release()
        writer.release()
        csv_file.close()
        cv2.destroyAllWindows()

    print("\n\n========== PROCESS COMPLETE ==========")
    print("Video:", OUTPUT_VIDEO)
    print("CSV  :", OUTPUT_CSV)
    print("=======================================")


if __name__ == "__main__":
    main()
