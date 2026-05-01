import numpy as np
from collections import deque
from typing import Dict, List, Optional
from datetime import datetime

from .signal_interpreter import interpret_signals
from .incident_rules import evaluate_incidents
from .explanation_engine import generate_explanation
from .dispatch_engine import get_dispatch_action

class IncidentDecisionEngine:
    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)
        self.frame_count = 0

    def add_signals(self, signals: Dict[str, float]):
        """
        Add new signals to history. Relaxed filtering to capture early warnings.
        """
        # Keep signals >= 0.2 to allow evidence build-up
        cleaned_signals = {k: (v if v >= 0.2 else 0.0) for k, v in signals.items()}
        self.history.append(cleaned_signals)
        self.frame_count += 1

    def fast_incident_check(self, signals: Dict[str, float]) -> Optional[Dict]:
        """
        Immediate assessment for single-frame critical threats.
        """
        risk_level, primary_incident, risk_score = evaluate_incidents(signals)
        
        # Fast path triggers for CRITICAL and HIGH for immediate response
        if risk_level in ["CRITICAL", "HIGH"]:
            dispatch = get_dispatch_action(primary_incident, risk_level)
            expl_data = generate_explanation(primary_incident, risk_level, signals)
            
            return {
                "risk_level": risk_level,
                "risk_score": risk_score,
                "primary_incident": primary_incident,
                "explanation": expl_data["explanation"],
                "recommended_action": expl_data["recommended_action"],
                "dispatch_action": dispatch,
                "confidence_score": signals.get(primary_incident.lower(), 0.0) if primary_incident != "NORMAL_ACTIVITY" else 0.0,
                "timestamp": datetime.now().isoformat(),
                "status": risk_level,
                "alert": dispatch
            }
        return None

    def process_decision(self, source_type: str = "live") -> Dict:
        """
        Responsive multi-stage intelligence pipeline with persistence reasoning.
        """
        if not self.history:
            return self._safe_response()

        current_signals = self.history[-1]
        history_list = list(self.history)
        
        # Stage 3 & 4: Reasoning & Scoring
        risk_level, primary_incident, risk_score = evaluate_incidents(current_signals, history_list)
        
        # Stage 7: Live Feed Stability (Optimized for Demo)
        if source_type == "webcam" or source_type == "live":
            # For CRITICAL, we only require 2 frames of consistency now
            if risk_level == "CRITICAL":
                if len(history_list) >= 2:
                    persistence_count = 0
                    for h in history_list[-2:]:
                        if any(h.get(k, 0.0) > 0.65 for k in ["fire", "violence", "weapon", "accident", "medical"]):
                            persistence_count += 1
                    
                    if persistence_count < 2:
                        risk_level = "HIGH" # Temporary downgrade if jittery
                else:
                    risk_level = "HIGH" # Escalating...

            # For HIGH, we allow immediate trigger if signal is strong (>0.75)
            # otherwise require 2 frames
            if risk_level == "HIGH":
                strong_signal = any(current_signals.get(k, 0.0) > 0.75 for k in ["fire", "violence", "weapon", "accident"])
                if not strong_signal and len(history_list) >= 2:
                    persistence_count = 0
                    for h in history_list[-2:]:
                        if any(h.get(k, 0.0) > 0.45 for k in ["fire", "violence", "weapon", "accident", "crowd"]):
                            persistence_count += 1
                    if persistence_count < 2:
                        risk_level = "MODERATE"

        # Noise Suppression
        if all(v < 0.3 for v in current_signals.values()) and risk_level == "SAFE":
            primary_incident = "NORMAL_ACTIVITY"
            risk_score = min(risk_score, 10.0)

        dispatch = get_dispatch_action(primary_incident, risk_level)
        expl_data = generate_explanation(primary_incident, risk_level, current_signals)
        
        response = {
            "risk_level": risk_level,
            "risk_score": float(risk_score),
            "primary_incident": primary_incident,
            "explanation": expl_data["explanation"],
            "recommended_action": expl_data["recommended_action"],
            "dispatch_action": dispatch,
            "confidence_score": float(current_signals.get(primary_incident.lower(), 0.0)) if primary_incident != "NORMAL_ACTIVITY" else 0.0,
            "timestamp": datetime.now().isoformat(),
            "status": risk_level,
            "alert": dispatch,
            "persistence_score": self._calculate_persistence(primary_incident.lower())
        }
        
        return response

    def _calculate_persistence(self, incident_key: str) -> float:
        if incident_key == "normal_activity" or not self.history:
            return 0.0
        scores = [h.get(incident_key, 0.0) for h in self.history]
        if not scores: return 0.0
        return sum(1 for s in scores if s > 0.3) / len(scores)

    def _safe_response(self) -> Dict:
        return {
            "risk_level": "SAFE",
            "risk_score": 0.0,
            "primary_incident": "NORMAL_ACTIVITY",
            "explanation": "System monitoring active. No immediate threats detected.",
            "recommended_action": "Continue standard monitoring.",
            "dispatch_action": "None",
            "confidence_score": 0.0,
            "timestamp": datetime.now().isoformat(),
            "status": "SAFE",
            "alert": None
        }
