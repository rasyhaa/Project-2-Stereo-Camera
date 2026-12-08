import cv2
import numpy as np
import os
import csv
import glob
import re
from datetime import datetime

# KONFIGURASI

VIDEO_DIR = "videos"
CALIBRATION_CANDIDATES = [
    "result/stereo_calibration.yaml",
    "stereo_calibration.yaml",
]
CALIBRATION_FILE = next(
    (path for path in CALIBRATION_CANDIDATES if os.path.isfile(path)),
    CALIBRATION_CANDIDATES[-1]
)
OUTPUT_DIR = "output/3d_measurement"
IMAGE_SIZE = (640, 480)  # width, height sesuai kalibrasi

NUM_DISPARITIES = 128    # kelipatan 16
BLOCK_SIZE = 5           # ganjil
MIN_DEPTH_CM = 20.0
MAX_DEPTH_CM = 500.0
PATCH_RADIUS = 5  # area 11x11; klik di bagian dalam permukaan objek
PLAYBACK_DELAY_MS = 50   # sekitar 30 FPS; bisa diperlambat dengan nilai lebih besar

WINDOW_NAME = "STEREO 3D MEASUREMENT - RECORDED VIDEO"

current_mode = "HEIGHT"
paused = True
current_frame_l = None
current_frame_r = None
current_disparity = None
click_points = []
measurements = {"HEIGHT": [], "WIDTH": [], "LENGTH": []}
latest_point = None
message = "Video dijeda. Pilih mode 1/2/3, lalu klik dua titik pada panel kiri."

MODE_LABELS = {"HEIGHT": "TINGGI", "WIDTH": "LEBAR", "LENGTH": "PANJANG"}
MODE_KEYS = {ord("1"): "HEIGHT", ord("2"): "WIDTH", ord("3"): "LENGTH"}
colors_for_panel = {"HEIGHT": (0, 255, 0), "WIDTH": (255, 180, 0), "LENGTH": (0, 200, 255)}


def find_latest_video_pair():
    """Cari pasangan left/right video dengan timestamp terbaru yang sama."""
    left_files = glob.glob(os.path.join(VIDEO_DIR, "left_video_*.mp4"))
    right_files = glob.glob(os.path.join(VIDEO_DIR, "right_video_*.mp4"))

    left_by_stamp = {}
    right_by_stamp = {}
    pattern_l = re.compile(r"left_video_(\d{8}_\d{6})\.mp4$")
    pattern_r = re.compile(r"right_video_(\d{8}_\d{6})\.mp4$")

    for path in left_files:
        match = pattern_l.search(os.path.basename(path))
        if match:
            left_by_stamp[match.group(1)] = path
    for path in right_files:
        match = pattern_r.search(os.path.basename(path))
        if match:
            right_by_stamp[match.group(1)] = path

    common = sorted(set(left_by_stamp) & set(right_by_stamp))
    if not common:
        raise FileNotFoundError(
            "Tidak ditemukan pasangan video left_video_TIMESTAMP.mp4 dan "
            "right_video_TIMESTAMP.mp4 dengan timestamp yang sama di folder videos/."
        )
    stamp = common[-1]
    return left_by_stamp[stamp], right_by_stamp[stamp], stamp


def load_calibration():
    fs = cv2.FileStorage(CALIBRATION_FILE, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"Tidak dapat membuka {CALIBRATION_FILE}")

    def read(name):
        value = fs.getNode(name).mat()
        if value is None or value.size == 0:
            raise RuntimeError(f"Node '{name}' tidak ditemukan/kosong di YAML")
        return value.astype(np.float64)

    K1, D1 = read("mtx_left"), read("dist_left")
    K2, D2 = read("mtx_right"), read("dist_right")
    R1, R2 = read("R1"), read("R2")
    P1, P2 = read("P1"), read("P2")
    fs.release()

    focal = float(P1[0, 0])
    cx, cy = float(P1[0, 2]), float(P1[1, 2])
    baseline = abs(float(P2[0, 3] / P2[0, 0]))

    map_l1, map_l2 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, IMAGE_SIZE, cv2.CV_32FC1)
    map_r1, map_r2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, IMAGE_SIZE, cv2.CV_32FC1)
    for name, item in {"map_l1": map_l1, "map_l2": map_l2, "map_r1": map_r1, "map_r2": map_r2}.items():
        if item is None or item.size == 0:
            raise RuntimeError(f"Rectification map {name} kosong")

    return focal, baseline, cx, cy, map_l1, map_l2, map_r1, map_r2


def create_matcher():
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=NUM_DISPARITIES, blockSize=BLOCK_SIZE,
        P1=8 * BLOCK_SIZE ** 2, P2=32 * BLOCK_SIZE ** 2,
        disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
        speckleRange=2, preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def calculate_disparity(frame_l, frame_r, matcher):
    gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
    return matcher.compute(gray_l, gray_r).astype(np.float32) / 16.0


def get_disparity_at(disparity, x, y):
    """
    Ambil median disparity dari area lokal.
    Tidak memakai ambang simpangan baku yang terlalu ketat karena permukaan
    objek polos sering hanya menghasilkan sedikit piksel disparity valid.
    """
    h, w = disparity.shape
    x0, x1 = max(0, x - PATCH_RADIUS), min(w, x + PATCH_RADIUS + 1)
    y0, y1 = max(0, y - PATCH_RADIUS), min(h, y + PATCH_RADIUS + 1)

    patch = disparity[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch > 0.5)]

    # Minimal 3 piksel valid untuk estimasi median.
    if valid.size < 3:
        print(
            f"[DISPARITY TIDAK VALID] pixel=({x},{y}), "
            f"valid={valid.size}/{patch.size}, "
            f"patch_min={float(np.min(patch)):.2f}, "
            f"patch_max={float(np.max(patch)):.2f}"
        )
        return None

    # Median mengurangi pengaruh beberapa nilai disparity ekstrem.
    value = float(np.median(valid))
    print(
        f"[DISPARITY] pixel=({x},{y}), "
        f"valid={valid.size}/{patch.size}, median={value:.3f}px, "
        f"std={float(np.std(valid)):.3f}px"
    )
    return value


def pixel_to_xyz_with_disparity(x, y, disparity_value, focal, baseline, cx, cy):
    """Konversi piksel ke XYZ menggunakan disparity yang sudah divalidasi."""
    if disparity_value is None or disparity_value <= 0.5:
        return None
    z = focal * baseline / disparity_value
    if not MIN_DEPTH_CM <= z <= MAX_DEPTH_CM:
        return None
    X = (x - cx) * z / focal
    Y = (y - cy) * z / focal
    return np.array([X, Y, z], dtype=np.float64)


def same_plane_distance(p1, p2, focal, baseline, cx, cy):
    """
    Estimasi jarak dua titik pada sisi datar yang sama menggunakan satu
    disparity bersama (median kedua titik). Selisih disparity tetap dicetak
    sebagai indikator kualitas, bukan langsung menggagalkan pengukuran.
    """
    d1, d2 = p1["disparity"], p2["disparity"]
    if d1 is None or d2 is None or d1 <= 0.5 or d2 <= 0.5:
        return None, None

    disparity_gap = abs(d1 - d2)
    common_disparity = float(np.median([d1, d2]))
    z = focal * baseline / common_disparity

    if not MIN_DEPTH_CM <= z <= MAX_DEPTH_CM:
        return None, disparity_gap

    x1, y1 = p1["pixel"]
    x2, y2 = p2["pixel"]
    dx = (x2 - x1) * z / focal
    dy = (y2 - y1) * z / focal
    distance = float(np.hypot(dx, dy))
    return distance, disparity_gap


def pixel_to_xyz(x, y, disparity, focal, baseline, cx, cy):
    d = get_disparity_at(disparity, x, y)
    if d is None:
        return None
    z = focal * baseline / d
    if not MIN_DEPTH_CM <= z <= MAX_DEPTH_CM:
        return None
    X = (x - cx) * z / focal
    Y = (y - cy) * z / focal
    return np.array([X, Y, z], dtype=np.float64), d


def on_mouse(event, x, y, flags, userdata):
    global click_points, latest_point, message
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if not paused or current_disparity is None:
        message = "Jeda video dahulu dengan SPACE sebelum memilih titik."
        return
    if not (0 <= x < IMAGE_SIZE[0] and 0 <= y < IMAGE_SIZE[1]):
        message = "Klik titik pada panel LEFT CAMERA saja."
        return

    result = pixel_to_xyz(x, y, current_disparity, userdata["focal"], userdata["baseline"], userdata["cx"], userdata["cy"])
    if result is None:
        message = "Disparity tidak valid di titik ini. Coba titik pada permukaan objek yang jelas/bertekstur."
        return

    xyz, d = result
    point = {"pixel": (x, y), "xyz": xyz, "disparity": d}
    click_points.append(point)
    latest_point = point

    print(
        f"[TITIK] pixel=({x},{y}) | disparity={d:.3f} px | "
        f"X={xyz[0]:.2f} cm, Y={xyz[1]:.2f} cm, Z={xyz[2]:.2f} cm"
    )

    if len(click_points) == 1:
        message = f"Titik 1: X={xyz[0]:.2f}, Y={xyz[1]:.2f}, Z={xyz[2]:.2f} cm. Klik titik ujung kedua."
    elif len(click_points) == 2:
        p1, p2 = click_points

        if current_mode in ("HEIGHT", "WIDTH"):
            distance, disparity_gap = same_plane_distance(
                p1, p2, userdata["focal"], userdata["baseline"],
                userdata["cx"], userdata["cy"]
            )
            if distance is None:
                message = (
                    "Disparity kedua titik tidak konsisten. "
                    "Klik ulang lebih ke tengah permukaan kotak."
                )
                print(
                    f"[DITOLAK] disparity titik berbeda {disparity_gap:.3f} px; "
                    f"d1={p1['disparity']:.3f}, d2={p2['disparity']:.3f}"
                )
                click_points = []
                return
        else:
            distance = float(np.linalg.norm(p2["xyz"] - p1["xyz"]))

        measurements[current_mode].append(
            {"p1": p1, "p2": p2, "distance_cm": distance}
        )
        print(
            f"[HASIL {MODE_LABELS[current_mode]}] {distance:.2f} cm | "
            f"Z1={p1['xyz'][2]:.2f} cm, Z2={p2['xyz'][2]:.2f} cm | "
            f"d1={p1['disparity']:.3f} px, d2={p2['disparity']:.3f} px"
        )
        if current_mode in ("HEIGHT", "WIDTH") and disparity_gap is not None:
            message = (
                f"{MODE_LABELS[current_mode]}: {distance:.2f} cm "
                f"(beda disparity {disparity_gap:.2f}px)."
            )
            if disparity_gap > 4.0:
                message += " Hasil perlu diverifikasi."
        else:
            message = (
                f"{MODE_LABELS[current_mode]}: {distance:.2f} cm. "
                "Pilih mode lain atau pasangan titik berikutnya."
            )
        click_points = []


def draw_point_label(image, point, label, color):
    """Gambar marker ringkas; koordinat ditampilkan di panel informasi, bukan di atas objek."""
    x, y = point["pixel"]
    cv2.circle(image, (x, y), 6, color, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 10, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, label, (x + 10, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)


def draw_overlay(left_image, frame_index, total_frames):
    """Overlay kamera kiri dibuat minimal agar objek dan titik tidak tertutup teks."""
    canvas = left_image.copy()
    colors = {"HEIGHT": (0, 255, 0), "WIDTH": (255, 180, 0), "LENGTH": (0, 200, 255)}

    # Garis dan marker pengukuran yang sudah selesai.
    for mode, entries in measurements.items():
        for idx, entry in enumerate(entries, start=1):
            p1, p2 = entry["p1"], entry["p2"]
            a, b, color = p1["pixel"], p2["pixel"], colors[mode]
            cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)
            draw_point_label(canvas, p1, "A", color)
            draw_point_label(canvas, p2, "B", color)

    # Titik pertama dari pasangan yang sedang dipilih.
    if len(click_points) == 1:
        draw_point_label(canvas, click_points[0], "P1", (0, 255, 255))

    # Header ringkas, tidak menutupi area utama objek.
    state = "PAUSED" if paused else "PLAYING"
    cv2.rectangle(canvas, (0, 0), (IMAGE_SIZE[0], 34), (0, 0, 0), -1)
    cv2.putText(canvas, f"{state} | FRAME {frame_index + 1}/{total_frames}",
                (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def draw_information_panel(display, frame_index, total_frames):
    """Panel informasi terpisah di bawah video agar teks tidak menumpuk pada objek."""
    y0 = IMAGE_SIZE[1]
    cv2.rectangle(display, (0, y0), (IMAGE_SIZE[0] * 2, y0 + 88), (20, 20, 20), -1)

    mode_text = MODE_LABELS[current_mode]
    cv2.putText(display, f"MODE: {mode_text}   |   SPACE: play/pause   LEFT/RIGHT: frame saat pause",
                (12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(display, "Klik 2 titik di kamera kiri  |  1 tinggi  2 lebar  3 panjang  |  U undo  C clear  E export  Q quit",
                (12, y0 + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1, cv2.LINE_AA)

    # Tampilkan koordinat titik terakhir pada baris tersendiri.
    if latest_point is not None:
        X, Y, Z = latest_point["xyz"]
        xyz_text = f"TITIK TERAKHIR: X={X:.2f} cm   Y={Y:.2f} cm   Z={Z:.2f} cm"
    else:
        xyz_text = "TITIK TERAKHIR: belum ada"
    cv2.putText(display, xyz_text, (12, y0 + 65), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (100, 255, 150), 1, cv2.LINE_AA)

    # Hasil dimensi diletakkan di kanan bawah, satu baris per dimensi.
    x_info = 760
    y_info = y0 + 22
    for mode in ("HEIGHT", "WIDTH", "LENGTH"):
        entries = measurements[mode]
        if entries:
            value = entries[-1]["distance_cm"]
            line = f"{MODE_LABELS[mode]}: {value:.2f} cm"
        else:
            line = f"{MODE_LABELS[mode]}: --"
        cv2.putText(display, line, (x_info, y_info), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, colors_for_panel[mode], 1, cv2.LINE_AA)
        y_info += 21

def export_csv(video_stamp):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"measurement_{video_stamp}_{datetime.now():%H%M%S}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Video_timestamp", "Dimension", "Pair", "Point", "Pixel_X", "Pixel_Y", "X_cm", "Y_cm", "Z_cm", "Disparity_px", "Distance_cm"])
        for mode, entries in measurements.items():
            for idx, entry in enumerate(entries, start=1):
                for label, point in (("A", entry["p1"]), ("B", entry["p2"])):
                    x, y = point["pixel"]
                    X, Y, Z = point["xyz"]
                    writer.writerow([video_stamp, MODE_LABELS[mode], idx, label, x, y, X, Y, Z, point["disparity"], entry["distance_cm"]])
    return path


def main():
    global paused, current_frame_l, current_frame_r, current_disparity
    global current_mode, click_points, measurements, message, latest_point

    left_path, right_path, stamp = find_latest_video_pair()
    print(f"Video kiri : {left_path}")
    print(f"Video kanan: {right_path}")
    print(f"Timestamp  : {stamp}")

    focal, baseline, cx, cy, map_l1, map_l2, map_r1, map_r2 = load_calibration()
    matcher = create_matcher()
    cap_l, cap_r = cv2.VideoCapture(left_path), cv2.VideoCapture(right_path)
    if not cap_l.isOpened() or not cap_r.isOpened():
        cap_l.release(); cap_r.release()
        raise RuntimeError("Salah satu file video tidak dapat dibuka.")

    total_l = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT))
    total_r = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = min(total_l, total_r)
    if total_frames <= 0:
        cap_l.release(); cap_r.release()
        raise RuntimeError("Video tidak memiliki frame yang dapat dibaca.")

    userdata = {"focal": focal, "baseline": baseline, "cx": cx, "cy": cy}
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 650)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse, userdata)

    frame_index = 0
    def read_frame(index, calculate_depth=False, sequential=False):
        # Saat playback, baca frame berurutan tanpa seek setiap frame.
        # Seek hanya diperlukan ketika pengguna melompat ke frame tertentu.
        if not sequential:
            cap_l.set(cv2.CAP_PROP_POS_FRAMES, index)
            cap_r.set(cv2.CAP_PROP_POS_FRAMES, index)

        ok_l, raw_l = cap_l.read()
        ok_r, raw_r = cap_r.read()
        if not ok_l or not ok_r:
            return None

        if raw_l.shape[1::-1] != IMAGE_SIZE or raw_r.shape[1::-1] != IMAGE_SIZE:
            raise RuntimeError(
                "Resolusi video tidak sama dengan resolusi kalibrasi "
                f"{IMAGE_SIZE}. Resolusi kiri={raw_l.shape[1::-1]}, "
                f"kanan={raw_r.shape[1::-1]}. Rekam ulang pada 640x480 "
                "atau kalibrasi ulang pada resolusi video tersebut."
            )

        rect_l = cv2.remap(raw_l, map_l1, map_l2, cv2.INTER_LINEAR)
        rect_r = cv2.remap(raw_r, map_r1, map_r2, cv2.INTER_LINEAR)

        # Disparity mahal dihitung hanya saat frame akan diukur.
        disp = calculate_disparity(rect_l, rect_r, matcher) if calculate_depth else None
        return rect_l, rect_r, disp

    loaded = read_frame(frame_index, calculate_depth=True)
    if loaded is None:
        cap_l.release(); cap_r.release()
        raise RuntimeError("Gagal membaca frame pertama dari pasangan video.")
    current_frame_l, current_frame_r, current_disparity = loaded

    print("\n=== STEREO 3D MEASUREMENT - VIDEO PLAYBACK ===")
    print(f"File kalibrasi: {CALIBRATION_FILE}")
    print(f"Focal length: {focal:.3f} px | Baseline: {baseline:.3f} cm")
    print(f"Resolusi kerja: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    print("SPACE play/pause | LEFT/RIGHT step saat pause | 1 tinggi | 2 lebar | 3 panjang")
    print("Klik dua titik pada panel kiri saat pause | U undo | C clear | E export CSV | Q quit\n")

    try:
        while True:
            display_l = draw_overlay(current_frame_l, frame_index, total_frames)
            display_r = current_frame_r.copy()
            cv2.rectangle(display_r, (0, 0), (IMAGE_SIZE[0], 34), (0, 0, 0), -1)
            cv2.putText(display_r, "RIGHT CAMERA", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            display = np.zeros((IMAGE_SIZE[1] + 88, IMAGE_SIZE[0] * 2, 3), dtype=np.uint8)
            display[:IMAGE_SIZE[1], :IMAGE_SIZE[0]] = display_l
            display[:IMAGE_SIZE[1], IMAGE_SIZE[0]:] = display_r
            draw_information_panel(display, frame_index, total_frames)
            # Pesan status ditampilkan kecil di pojok kanan bawah panel.
            cv2.putText(display, message[:54], (760, IMAGE_SIZE[1] + 83), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(30 if paused else PLAYBACK_DELAY_MS) & 0xFF  # tetap refresh saat pause agar titik klik langsung muncul
            if key == ord("q"):
                break
            elif key == 32:  # SPACE
                paused = not paused
                click_points = []
                if paused:
                    # Hitung disparity sekali saat masuk mode pause.
                    current_disparity = calculate_disparity(current_frame_l, current_frame_r, matcher)
                    message = "Video dijeda. Pilih mode dan klik dua titik."
                else:
                    current_disparity = None
                    message = "Video diputar. Jeda dengan SPACE untuk memilih titik."
            elif key in (81, 2, 2424832):  # left arrow variants
                if paused:
                    frame_index = max(0, frame_index - 1)
                    loaded = read_frame(frame_index, calculate_depth=True)
                    if loaded:
                        current_frame_l, current_frame_r, current_disparity = loaded
            elif key in (83, 3, 2555904):  # right arrow variants
                if paused:
                    frame_index = min(total_frames - 1, frame_index + 1)
                    loaded = read_frame(frame_index, calculate_depth=True)
                    if loaded:
                        current_frame_l, current_frame_r, current_disparity = loaded
            elif key in MODE_KEYS:
                current_mode = MODE_KEYS[key]
                click_points = []
                message = f"Mode {MODE_LABELS[current_mode]} aktif. Klik dua titik pada panel kiri."
            elif key == ord("c"):
                click_points = []
                measurements = {"HEIGHT": [], "WIDTH": [], "LENGTH": []}
                latest_point = None
                message = "Semua titik dan hasil pengukuran dibersihkan."
            elif key == ord("u"):
                if click_points:
                    click_points.pop()
                    message = "Titik terakhir dibatalkan."
                else:
                    removed = False
                    for mode in ("LENGTH", "WIDTH", "HEIGHT"):
                        if measurements[mode]:
                            measurements[mode].pop(); removed = True; break
                    message = "Pengukuran terakhir dibatalkan." if removed else "Belum ada pengukuran untuk dibatalkan."
            elif key == ord("e"):
                path = export_csv(stamp)
                message = f"CSV tersimpan: {path}"
                print(message)

            if not paused:
                frame_index += 1
                if frame_index >= total_frames:
                    frame_index = total_frames - 1
                    paused = True
                    current_disparity = calculate_disparity(current_frame_l, current_frame_r, matcher)
                    message = "Video selesai. Tekan LEFT untuk mundur atau SPACE untuk memutar lagi."
                else:
                    loaded = read_frame(frame_index, calculate_depth=False, sequential=True)
                    if loaded is None:
                        paused = True
                        message = "Tidak dapat membaca frame berikutnya; video dijeda."
                    else:
                        current_frame_l, current_frame_r, current_disparity = loaded
    finally:
        cap_l.release(); cap_r.release()
        cv2.destroyAllWindows()
    print("Program selesai.")


if __name__ == "__main__":
    main()
