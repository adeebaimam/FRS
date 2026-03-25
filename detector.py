import cv2
from ultralytics import YOLO

model = YOLO("yolov8n-face.pt")

def detect_faces(frame):
    results = model(frame, device='cpu', conf=0.5)

    boxes = []

    for r in results:
        print("Detections:", len(r.boxes) if r.boxes is not None else 0)

        if r.boxes is None:
            continue

        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            boxes.append((x1, y1, x2, y2, conf))

    return boxes