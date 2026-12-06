import cv2

camera_ids = [2, 3, 4, 5]

for camera_id in camera_ids:
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)

    if cap.isOpened():
        ret, frame = cap.read()
        print(f"Camera {camera_id}: Opened, frame={ret}")

        if ret:
            cv2.imshow(f"Camera {camera_id}", frame)
            cv2.waitKey(1000)

    else:
        print(f"Camera {camera_id}: Failed")

    cap.release()

cv2.destroyAllWindows()