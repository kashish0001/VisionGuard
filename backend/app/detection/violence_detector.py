import cv2
import numpy as np

def detect_violence(image: np.ndarray) -> tuple[bool, float]:
    """
    Simulated violence detection using fast optical flow/motion heuristics.
    Returns (detected, confidence).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (21, 21), 0)
    
    # We simulate violence by looking for a high amount of erratic high-frequency edges
    edges = cv2.Canny(blurred, 50, 150)
    edge_density = np.sum(edges > 0) / (image.shape[0] * image.shape[1])
    
    # Heuristic threshold for "chaotic movement/violence"
    confidence = min(edge_density * 10, 0.95)
    detected = confidence > 0.6
    
    return detected, float(confidence)
