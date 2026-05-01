import cv2
import numpy as np

def detect_accident(image: np.ndarray) -> tuple[bool, float]:
    """
    Simulated accident detection heuristic.
    Returns (detected, confidence).
    """
    # Accident heuristic: Large overlapping contours simulating crashed vehicles
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    large_contours = [c for c in contours if cv2.contourArea(c) > 2000]
    
    confidence = min(len(large_contours) * 0.2, 0.88)
    detected = confidence > 0.7
    
    return detected, float(confidence)
