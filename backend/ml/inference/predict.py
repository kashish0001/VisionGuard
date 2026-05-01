import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Define paths
BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"

# Global Model Cache
MODELS = {}
BASE_MODEL = None

class ConfidenceCalibrationLayer:
    def __init__(self):
        self.calibrations = {
            "fire": {"scale": 1.2, "bias": 0.0, "min_conf": 0.2},
            "violence": {"scale": 0.9, "bias": 0.0, "min_conf": 0.4},
            "weapon": {"scale": 1.2, "bias": 0.0, "min_conf": 0.3},
            "accident": {"scale": 1.0, "bias": 0.0, "min_conf": 0.5},
            "crowd": {"scale": 0.8, "bias": 0.0, "min_conf": 0.3}
        }

    def normalize(self, score: float, category: str) -> float:
        cal = self.calibrations.get(category, {"scale": 1.0, "bias": 0.0, "min_conf": 0.25})
        if score < cal["min_conf"]: return 0.0
        return float(np.clip((score * cal["scale"]) + cal["bias"], 0.0, 1.0))

calibrator = ConfidenceCalibrationLayer()

def calculate_iou(box1, box2):
    """Calculate Intersection over Union of two boxes."""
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

def detect_fire_smoke_v2(img) -> float:
    """
    Refined Fire & Smoke: Requires both color AND high-intensity 'fire-core' detection.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 1. Fire Color (Orange/Yellow/Red)
    lower_fire = np.array([0, 120, 120]) # Higher saturation/value required
    upper_fire = np.array([45, 255, 255])
    mask_fire = cv2.inRange(hsv, lower_fire, upper_fire)
    
    # 2. Fire Core (Very bright spots)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask_core = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY) # Higher core threshold
    
    # Intersection of color and brightness
    mask_combined = cv2.bitwise_and(mask_fire, mask_core)
    
    # Check for clusters
    fire_pixels = cv2.countNonZero(mask_combined)
    total_pixels = img.shape[0] * img.shape[1]
    fire_ratio = fire_pixels / total_pixels
    
    # Fire score
    raw_score = min(1.0, fire_ratio * 300.0)
    return raw_score

def load_all_models():
    global MODELS, BASE_MODEL
    BASE_MODEL = YOLO("yolov8n.pt") 
    
    configs = {
        "fire": "fire_model.pt",
        "violence": "violence_model.pt",
        "weapon": "weapon_model.pt",
        "accident": "accident_model.pt"
    }
    
    for k, v in configs.items():
        p = WEIGHTS_DIR / v
        if p.exists() and p.stat().st_size > 5000000:
            m = YOLO(str(p))
            # Determine if it's a real specialized model or a COCO placeholder
            if "fire" in m.names.values() or "weapon" in m.names.values() or len(m.names) < 20:
                MODELS[k] = m
                print(f"Loaded specialized model: {k}")
            else:
                MODELS[k] = "PLACEHOLDER"
                print(f"Detected placeholder model for {k}, using heuristics.")
        else:
            MODELS[k] = None

load_all_models()

def predict_image(image_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None: return {"detections": {}, "preview_detections": [], "person_detected": False}
    
    results_dict = {
        "detections": {
            "fire": 0.0, "violence": 0.0, "weapon": 0.0, "accident": 0.0, "crowd": 0.0,
            "person": 0.0
        },
        "preview_detections": [],
        "person_detected": False,
        "weapon_detected": False,
        "fire_detected": False
    }

    # 1. Base YOLO Pass
    base_results = BASE_MODEL.predict(source=img, save=False, verbose=False)
    person_boxes = []
    vehicle_boxes = []

    for r in base_results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            if cls == 0: # Person
                person_boxes.append([x1, y1, x2, y2])
                results_dict["person_detected"] = True
                results_dict["detections"]["person"] = max(results_dict["detections"]["person"], conf)
                results_dict["preview_detections"].append({"label": "PERSON", "confidence": conf, "bbox": [int(x1), int(y1), int(x2), int(y2)]})
            
            elif cls in [2, 3, 5, 7]: # car, bike, bus, truck
                vehicle_boxes.append({"bbox": [x1, y1, x2, y2], "conf": conf})
                results_dict["preview_detections"].append({"label": "VEHICLE", "confidence": conf, "bbox": [int(x1), int(y1), int(x2), int(y2)]})

            elif cls in [43, 76]: # knife, scissors (Weapon proxy)
                results_dict["detections"]["weapon"] = max(results_dict["detections"]["weapon"], conf * 0.8)
                results_dict["preview_detections"].append({"label": "WEAPON_PROXY", "confidence": conf, "bbox": [int(x1), int(y1), int(x2), int(y2)]})

    # 2. Heuristics & Specialized Models
    # Fire
    fire_score = detect_fire_smoke_v2(img)
    results_dict["detections"]["fire"] = calibrator.normalize(fire_score, "fire")
    if results_dict["detections"]["fire"] > 0.4:
        results_dict["fire_detected"] = True
        results_dict["preview_detections"].append({"label": "FIRE/SMOKE", "confidence": fire_score, "bbox": [0, 0, img.shape[1], img.shape[0]]})

    # Accident Heuristic (IOU-based)
    # Filter for high-confidence vehicles only to avoid false overlaps
    v_boxes = [v['bbox'] for v in vehicle_boxes if v['conf'] > 0.65]
    
    acc_score = 0.0
    if len(v_boxes) >= 2:
        for i in range(len(v_boxes)):
            for j in range(i+1, len(v_boxes)):
                b1, b2 = v_boxes[i], v_boxes[j]
                iou = calculate_iou(b1, b2)
                
                if iou > 0.15:
                    acc_score = max(acc_score, 0.92)
                elif iou > 0.005:
                    acc_score = max(acc_score, 0.82)
    
    if acc_score > 0:
        results_dict["detections"]["accident"] = calibrator.normalize(acc_score, "accident")
    elif len(vehicle_boxes) > 10: # Heavy congestion
        results_dict["detections"]["accident"] = calibrator.normalize(0.3, "accident")

    # Violence Heuristic (Person proximity + density)
    if len(person_boxes) >= 2:
        # Check for very close proximity between persons
        proximity_hits = 0
        for i in range(len(person_boxes)):
            for j in range(i+1, len(person_boxes)):
                b1, b2 = person_boxes[i], person_boxes[j]
                c1 = [(b1[0]+b1[2])/2, (b1[1]+b1[3])/2]
                c2 = [(b2[0]+b2[2])/2, (b2[1]+b2[3])/2]
                dist = np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)
                # If centers are closer than half the width of a person
                if dist < (b1[2]-b1[0]) * 0.7: proximity_hits += 1
        
        if proximity_hits > 0:
            v_score = min(1.0, proximity_hits * 0.3 + len(person_boxes) * 0.05)
            results_dict["detections"]["violence"] = calibrator.normalize(v_score, "violence")
    
    # Crowd Density
    results_dict["detections"]["crowd"] = calibrator.normalize(min(1.0, len(person_boxes) / 15.0), "crowd")

    # 3. Specialized Models (Only if they are real)
    for k, model in MODELS.items():
        if isinstance(model, YOLO):
            res = model.predict(source=img, save=False, verbose=False)
            max_c = 0.0
            for r in res:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    cls_name = model.names[int(box.cls[0])].lower()
                    
                    # Only count if the class name matches our expectation
                    if (k == "fire" and "fire" in cls_name) or \
                       (k == "violence" and "fight" in cls_name) or \
                       (k == "weapon" and ("weapon" in cls_name or "gun" in cls_name)) or \
                       (k == "accident" and "crash" in cls_name):
                        max_c = max(max_c, conf)
            
            results_dict["detections"][k] = max(results_dict["detections"][k], calibrator.normalize(max_c, k))

    # Summary
    d = results_dict["detections"]
    print(f"PERCEPTION -> F:{d['fire']:.2f} V:{d['violence']:.2f} W:{d['weapon']:.2f} A:{d['accident']:.2f} C:{d['crowd']:.2f}")

    return results_dict

