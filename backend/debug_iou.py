import cv2
import numpy as np
from ultralytics import YOLO

def calculate_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2
    xi1 = max(x1, x3)
    yi1 = max(y1, y3)
    xi2 = min(x2, x4)
    yi2 = min(y2, y4)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x4 - x3) * (y4 - y3)
    union_area = box1_area + box2_area - inter_area
    if union_area == 0: return 0
    return inter_area / union_area

model = YOLO("yolov8n.pt")
img_path = r"C:\Users\kashi\.gemini\antigravity\brain\182f0169-2252-4f5a-8bae-1b634633860c\car_crash_test_1777448678759.png"
img = cv2.imread(img_path)
results = model.predict(source=img, save=False, verbose=False)

v_boxes = []
for r in results:
    for box in r.boxes:
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        if cls in [2, 3, 5, 7] and conf > 0.6:
            v_boxes.append(box.xyxy[0].tolist())

print(f"Found {len(v_boxes)} high-conf vehicles")
max_iou = 0
for i in range(len(v_boxes)):
    for j in range(i+1, len(v_boxes)):
        iou = calculate_iou(v_boxes[i], v_boxes[j])
        if iou > 0:
            print(f"IOU between {i} and {j}: {iou:.4f}")
        max_iou = max(max_iou, iou)

print(f"Final max_iou: {max_iou:.4f}")
