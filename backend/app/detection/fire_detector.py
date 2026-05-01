import cv2
import numpy as np

def detect_fire(image: np.ndarray) -> bool:
    """
    Detect fire using HSV color thresholding (red/orange/yellow ranges).
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define ranges for fire-like colors
    # Lower bound for red/orange
    lower_fire1 = np.array([0, 120, 70])
    upper_fire1 = np.array([20, 255, 255])
    
    # Upper bound for red (HSV wraps around)
    lower_fire2 = np.array([160, 120, 70])
    upper_fire2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_fire1, upper_fire1)
    mask2 = cv2.inRange(hsv, lower_fire2, upper_fire2)
    
    fire_mask = cv2.bitwise_or(mask1, mask2)
    
    # Calculate percentage of "fire" pixels
    fire_pixels = cv2.countNonZero(fire_mask)
    total_pixels = image.shape[0] * image.shape[1]
    
    fire_ratio = fire_pixels / float(total_pixels)
    
    # Threshold for detection (e.g., 1% of the image)
    return fire_ratio > 0.01
