import os
import base64
import json
import cv2
import numpy as np
from openai import OpenAI
from typing import List, Dict

class AIAnalyst:
    """
    High-reliability AI Analyst using GPT-4o for multi-frame incident reasoning.
    Designed to eliminate false positives and follow strict evidence-based rules.
    """
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        # Initialize client only if key exists
        if self.api_key and self.api_key.startswith("sk-"):
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
            
        self.model = "gpt-4o"

    def encode_image(self, image):
        """Encodes an OpenCV image (numpy array) to base64 string."""
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')

    def analyze(self, frames: List[np.ndarray]) -> Dict:
        """
        Runs multi-frame visual reasoning using the strict prompt provided.
        """
        if not self.client:
            return {
                "scene_type": "offline",
                "fire_score": 0,
                "accident_score": 0,
                "violence_score": 0,
                "medical_score": 0,
                "total_score": 0,
                "severity": "SAFE",
                "explanation": "AI Analyst is offline (Missing API Key). Monitoring with Layer 1 only."
            }

        prompt = """
You are an AI Emergency Surveillance Analyst.
You analyze a sequence of video frames extracted from CCTV or webcam footage.
Your job is to detect REAL-WORLD SAFETY INCIDENTS, not guess from aesthetics.

You MUST follow a strict multi-step reasoning process before deciding.

STEP 1 — Scene Understanding
Carefully analyze ALL frames and describe:
• Environment type (road, room, office, street, vehicle, public area)
• Visible humans, vehicles, fire, smoke, weapons, abnormal motion
• Whether the scene is static or dynamic across frames
If frames show normal daily activity → assume SAFE unless strong evidence exists.

STEP 2 — Incident Evidence Check
You must check EACH category independently.

FIRE SCORE (0-25)
Evidence required: Visible flames, Visible smoke, Burning objects, Rapid orange flickering light.
If none visible → score MUST be 0.

ACCIDENT SCORE (0-25)
Evidence required: Vehicle collision, Falling person, Person lying motionless, Broken objects / crash debris.
If no impact or fall → score MUST be 0.

VIOLENCE SCORE (0-25)
Evidence required: Fighting / hitting / weapons, Aggressive chase, Threatening gestures.
If none → score MUST be 0.

MEDICAL EMERGENCY SCORE (0-25)
Evidence required: Person collapsed, Unconscious body, Sudden abnormal posture change.
If person is sitting, standing, walking normally → score MUST be 0.

STEP 3 — Anti-Hallucination Rules
You are FORBIDDEN to assume incidents based on:
Lighting color, Shadows, Camera blur, A person sitting still, A single ambiguous frame.
You MUST require clear visual evidence across multiple frames.
If evidence is weak or unclear → output SAFE.
False alarms are worse than missed events.

STEP 4 — Final Scoring
Total Risk Score = sum of all categories (0-100)
Score Meaning:
0-20 → SAFE / Normal activity
21-50 → Suspicious, monitor
51-75 → Potential incident
76-100 → Emergency

STEP 5 — Output STRICT JSON
Return ONLY this JSON:
{
"scene_type": "",
"fire_score": 0,
"accident_score": 0,
"violence_score": 0,
"medical_score": 0,
"total_score": 0,
"severity": "",
"explanation": ""
}
"""

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ]
            }
        ]

        # Add frames to message (max 8 frames for performance/token limit)
        sampled_frames = frames[:8]
        for frame in sampled_frames:
            # Resize frame to avoid massive payloads (max 1024px)
            h, w = frame.shape[:2]
            if w > 1024:
                ratio = 1024 / w
                frame = cv2.resize(frame, (1024, int(h * ratio)))
                
            base64_image = self.encode_image(frame)
            messages[0]["content"].append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            })

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
                top_p=0.1
            )
            
            result_str = response.choices[0].message.content
            result = json.loads(result_str)
            
            # Map LLM severity to system severity
            score = result.get("total_score", 0)
            if score >= 76:
                result["severity"] = "CRITICAL"
            elif score >= 51:
                result["severity"] = "HIGH"
            elif score >= 21:
                result["severity"] = "MODERATE"
            else:
                result["severity"] = "SAFE"
                
            return result
            
        except Exception as e:
            print(f"AI Analyst Error: {e}")
            return {
                "scene_type": "error",
                "fire_score": 0,
                "accident_score": 0,
                "violence_score": 0,
                "medical_score": 0,
                "total_score": 0,
                "severity": "SAFE",
                "status": "error",
                "explanation": f"AI reasoning layer failed: {str(e)}"
            }

ai_analyst = AIAnalyst()
