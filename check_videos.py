import cv2
import os

video_files = [
    "videos/left_video_20261205_231630.mp4",
    "videos/right_video_20261205_231630.mp4",
    "videos/left_video_20261205_232217.mp4",
    "videos/right_video_20261205_232217.mp4"
]

for path in video_files:
    cap = cv2.VideoCapture(path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frames / fps if fps > 0 else 0

    print(f"\n{os.path.basename(path)}")
    print(f"Resolution : {width}x{height}")
    print(f"FPS        : {fps}")
    print(f"Frames     : {frames}")
    print(f"Duration   : {duration:.2f} seconds")

    cap.release()