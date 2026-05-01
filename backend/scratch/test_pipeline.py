import sys
import os
from pathlib import Path

# Add backend to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.detection.pipeline import analyze_image
import cv2
import numpy as np

def test_pipeline():
    print("--- VisionGuard Pipeline Intelligence Test ---")
    
    # 1. Create a dummy "Incident" image (just noise or a red square for fire)
    test_img_path = "test_incident.jpg"
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Add some red for fire-like color
    img[:, :, 2] = 200 
    cv2.imwrite(test_img_path, img)
    
    print(f"Testing with image: {test_img_path}")
    
    try:
        results = analyze_image(test_img_path)
        print("\n[RESULT OVERVIEW]")
        print(f"Risk Level: {results.get('risk_level')}")
        print(f"Risk Score: {results.get('risk_score')}")
        print(f"Signals: {results.get('signals')}")
        
        if results.get('risk_level') == "SAFE" and any(v > 0.4 for v in results.get('signals', {}).values()):
            print("\n🚨 BUG DETECTED: Signal exists but result is SAFE!")
        elif results.get('risk_level') != "SAFE":
            print("\n✅ SUCCESS: Incident detected correctly.")
        else:
            print("\nℹ️ INFO: Result is SAFE (maybe signals were too low).")
            
    except Exception as e:
        print(f"Test Failed: {e}")
    finally:
        if os.path.exists(test_img_path):
            os.remove(test_img_path)

if __name__ == "__main__":
    test_pipeline()
