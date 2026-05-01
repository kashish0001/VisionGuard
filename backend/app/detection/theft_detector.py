import cv2
import numpy as np

def detect_theft(image: np.ndarray) -> tuple[bool, float]:
    """
    Simulated theft detection heuristic.
    Returns (detected, confidence).
    """
    # Simple heuristic: looking for sharp contrast objects (like a grabbed bag) 
    # near the edges of the frame simulating someone running out.
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Mask out the center
    mask = np.ones((h, w), dtype=np.uint8) * 255
    cv2.rectangle(mask, (int(w*0.2), int(h*0.2)), (int(w*0.8), int(h*0.8)), 0, -1)
    
    masked_edges = cv2.Canny(gray, 100, 200)
    masked_edges = cv2.bitwise_and(masked_edges, masked_edges, mask=mask)
    
    edge_density = np.sum(masked_edges > 0) / (h * w)
    confidence = min(edge_density * 15, 0.90)
    detected = confidence > 0.65
    
    return detected, float(confidence)
