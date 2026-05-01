import cv2
import numpy as np

def detect_loitering(image: np.ndarray) -> tuple[bool, float]:
    """
    Simulated loitering detection heuristic.
    Returns (detected, confidence).
    """
    # Loitering heuristic: static blobs in the scene.
    # Without temporal context, we just simulate by finding vertical-ish shapes 
    # of a certain size.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    loiter_score = 0.0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h > w * 1.5 and h > 50: # Looks like a standing person
            loiter_score += 0.3
            
    confidence = min(loiter_score, 0.92)
    detected = confidence > 0.75
    
    return detected, float(confidence)
