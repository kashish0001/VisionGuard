import cv2
import numpy as np

def detect_weapon(image: np.ndarray) -> bool:
    """
    Heuristic-based weapon detection (e.g. knives).
    Looks for long, thin, metallic-like objects using contours and aspect ratios.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    weapon_detected = False
    
    for cnt in contours:
        # Ignore very small contours
        if cv2.contourArea(cnt) < 500:
            continue
            
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h if h != 0 else 0
        
        # Weapons like knives or guns often have an extreme aspect ratio (long and thin)
        if aspect_ratio > 3.0 or aspect_ratio < 0.33:
            weapon_detected = True
            break
            
    return weapon_detected
