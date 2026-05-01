import cv2
import numpy as np

def detect_person(image: np.ndarray) -> bool:
    """
    Detect person using OpenCV's built-in HOG descriptor.
    """
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    
    # Resize image for faster detection
    height, width = image.shape[:2]
    # Keep ratio, but limit width to 600px for speed
    if width > 600:
        ratio = 600.0 / width
        image = cv2.resize(image, (600, int(height * ratio)))
        
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    boxes, weights = hog.detectMultiScale(gray, winStride=(8,8), padding=(4,4), scale=1.05)
    
    return len(boxes) > 0
