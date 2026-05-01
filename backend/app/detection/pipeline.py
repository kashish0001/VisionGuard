import sys
import os
import cv2
import tempfile
from pathlib import Path
from typing import List

# Add backend directory to sys.path to ensure absolute imports work
backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.append(str(backend_dir))

from ml.inference.predict import predict_image
from app.core.ai_analyst import ai_analyst

def extract_frames(video_path: str, num_frames: int = 6) -> List:
    """
    CRITICAL FIX: Extracts evenly spaced frames from a video for multi-frame analysis.
    """
    import cv2
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return []
        
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # Fallback for streams/cameras with no frame count
        ret, frame = cap.read()
        if ret: frames.append(frame)
        cap.release()
        return frames

    indices = [int(total*i/num_frames) for i in range(num_frames)]

    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()
    return frames

def analyze_image(image_path: str) -> dict:
    """
    Runs dual-layer perception: 
    Layer 1: YOLO Object Detection (Fast)
    Layer 2: AI Analyst Reasoning (Deep)
    """
    print(f"PIPELINE -> Analyzing image: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        return {"signals": {}, "preview_detections": [], "person_detected": False, "image_path": image_path}

    # Layer 1: YOLO (for bounding boxes and fast signals)
    try:
        raw_data = predict_image(image_path)
        yolo_signals = raw_data.get("detections", {})
        print(f"PIPELINE -> Layer 1 (YOLO) Signals: {yolo_signals}")
    except Exception as e:
        print(f"YOLO Inference error: {e}")
        raw_data = {"detections": {}, "preview_detections": []}
        yolo_signals = {}

    # Layer 2: AI Analyst (for high-reliability reasoning)
    ai_result = ai_analyst.analyze([img])
    print(f"PIPELINE -> Layer 2 (AI Analyst) Result: {ai_result.get('severity', 'UNKNOWN')}")
    
    # 3. FUSION LOGIC (Layer 1 + Layer 2)
    # If AI failed, we use YOLO exclusively. Otherwise we take the maximum.
    signals = {
        "fire": max(yolo_signals.get("fire", 0.0), ai_result.get("fire_score", 0) / 25.0),
        "accident": max(yolo_signals.get("accident", 0.0), ai_result.get("accident_score", 0) / 25.0),
        "violence": max(yolo_signals.get("violence", 0.0), ai_result.get("violence_score", 0) / 25.0),
        "medical": max(ai_result.get("medical_score", 0) / 25.0, 0.0), # Medical usually LLM only
        "person": 1.0 if raw_data.get("person_detected") else 0.0,
        "loitering": yolo_signals.get("loitering", 0.0),
        "crowd": yolo_signals.get("crowd_density", 0.0),
        "intrusion": yolo_signals.get("intrusion", 0.0)
    }

    # Deterministic Fusion Rule
    incident_types = {k: v for k, v in signals.items() if k != "person"}
    primary_cat = max(incident_types, key=incident_types.get)
    max_signal = incident_types[primary_cat]
    
    fusion_severity = "SAFE"
    primary_incident = "NORMAL_ACTIVITY"
    explanation = "System monitoring active. No immediate threats detected."
    
    if max_signal > 0.85: 
        fusion_severity = "CRITICAL"
        primary_incident = primary_cat.upper()
    elif max_signal > 0.65: 
        fusion_severity = "HIGH"
        primary_incident = primary_cat.upper()
    elif max_signal > 0.4: 
        fusion_severity = "MODERATE"
        primary_incident = primary_cat.upper()

    if primary_incident != "NORMAL_ACTIVITY":
        explanation = f"Potential {primary_incident} detected with confidence {max_signal:.2f}."

    print(f"PIPELINE -> Fusion Decision: {fusion_severity} ({primary_incident}) (Max Signal: {max_signal:.2f})")

    return {
        "signals": signals,
        "preview_detections": raw_data.get("preview_detections", []),
        "person_detected": signals["person"] > 0.1,
        "fire_detected": signals["fire"] > 0.1,
        "weapon_detected": raw_data.get("weapon_detected", False),
        "risk_level": fusion_severity,
        "risk_score": max_signal * 100,
        "primary_incident": primary_incident,
        "explanation": explanation,
        "dispatch_action": "EMERGENCY_SERVICES" if fusion_severity == "CRITICAL" else ("SECURITY_TEAM" if fusion_severity == "HIGH" else "None"),
        "recommended_action": "Immediate evacuation recommended." if fusion_severity == "CRITICAL" else "Monitor scene closely.",
        "image_path": image_path,
        "ai_analysis": ai_result 
    }

def analyze_video(video_path: str, engine_instance) -> dict:
    """
    Analyzes video using the multi-frame AI Analyst (Layer 2) and YOLO (Layer 1).
    """
    print(f"PIPELINE -> Analyzing video: {video_path}")
    # 1. Extract frames for the AI Analyst
    frames = extract_frames(video_path, num_frames=6)
    if not frames:
        raise ValueError(f"Could not extract frames from {video_path}")
        
    # 2. Run Deep Multi-Frame Analysis
    ai_result = ai_analyst.analyze(frames)
    
    # 3. Use the middle frame for Layer 1 YOLO bounding boxes
    mid_idx = len(frames) // 2
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        cv2.imwrite(tmp.name, frames[mid_idx])
        layer1_data = analyze_image(tmp.name)
        os.remove(tmp.name)

    # 4. Final Decision Fusion
    # We take the best of AI result and Layer 1 fusion
    severity = layer1_data["risk_level"]
    if ai_result.get("severity") != "SAFE" and ai_result.get("status") != "error":
        # If AI detected something, it overrides YOLO unless YOLO is higher
        severity = severity if severity == "CRITICAL" else ai_result["severity"]

    final_decision = {
        "risk_level": severity,
        "risk_score": layer1_data["risk_score"],
        "primary_incident": ai_result.get("scene_type", layer1_data.get("primary_incident", "UNKNOWN")).upper(),
        "explanation": ai_result.get("explanation", layer1_data.get("explanation", "AI analyzed frame sequence.")),
        "status": severity,
        "alert": severity if severity != "SAFE" else None,
        "dispatch_action": "EMERGENCY_SERVICES" if severity == "CRITICAL" else "SECURITY_TEAM",
        "confidence_score": 0.95 if ai_analyst.client else 0.5,
        "signals": layer1_data["signals"],
        "preview_detections": layer1_data["preview_detections"],
        "person_detected": layer1_data["person_detected"],
        "fire_detected": layer1_data["fire_detected"],
        "weapon_detected": layer1_data["weapon_detected"],
        "recommended_action": "Evacuate and Dispatch" if severity == "CRITICAL" else "Monitor scene",
        "image_path": video_path # In video context, this is the video_path
    }

    print(f"PIPELINE -> Final Video Decision: {severity}")
    return final_decision
