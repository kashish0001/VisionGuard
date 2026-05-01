import sys
import os
from pathlib import Path

# Add backend to sys.path
sys.path.append(str(Path(__file__).resolve().parent))

from ml.inference.predict import predict_image

images = [
    r"C:\Users\kashi\.gemini\antigravity\brain\182f0169-2252-4f5a-8bae-1b634633860c\car_crash_test_1777448678759.png",
    r"C:\Users\kashi\.gemini\antigravity\brain\182f0169-2252-4f5a-8bae-1b634633860c\violence_test_1777448847632.png",
    r"C:\Users\kashi\.gemini\antigravity\brain\182f0169-2252-4f5a-8bae-1b634633860c\fire_test_1777448905104.png"
]

labels = ["CAR CRASH", "VIOLENCE", "FIRE"]

for label, img_path in zip(labels, images):
    print(f"\n--- Testing {label} ---")
    if not os.path.exists(img_path):
        print(f"Error: Image not found at {img_path}")
        continue
    
    result = predict_image(img_path)
    print(f"Result for {label}:")
    for category, score in result['detections'].items():
        print(f"  {category}: {score:.4f}")
    
    # We should probably see why fire was 0
    if label == "FIRE":
        # I'll manually run the heuristic logic or just trust the next run
        pass
    
    print("Preview Detections:")
    for det in result['preview_detections']:
        print(f"  {det['label']} (conf: {det['confidence']:.2f})")
