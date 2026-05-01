from typing import Dict, List, Tuple, Optional

def get_max_severity(s1: str, s2: str) -> str:
    order = ["SAFE", "LOW", "MODERATE", "HIGH", "CRITICAL"]
    if order.index(s1) >= order.index(s2):
        return s1
    return s2

def evaluate_incidents(signals: Dict[str, float], history: List[Dict[str, float]] = None) -> Tuple[str, str, float]:
    """
    Evaluates signals against logic rules to determine primary incident and severity.
    Optimized for responsiveness: Lower thresholds and faster escalation.
    """
    fire = signals.get("fire", 0.0)
    violence = signals.get("violence", 0.0)
    weapon = signals.get("weapon", 0.0)
    accident = signals.get("accident", 0.0)
    crowd = signals.get("crowd", 0.0)
    loitering = signals.get("loitering", 0.0)
    person = signals.get("person", 0.0)
    medical = signals.get("medical", 0.0)
    
    risk_level = "SAFE"
    primary_incident = "NORMAL_ACTIVITY"
    
    # Unified Priority List (Order matters: earlier is higher priority if scores equal)
    categories = [
        ("FIRE", fire),
        ("WEAPON", weapon),
        ("VIOLENCE", violence),
        ("ACCIDENT", accident),
        ("MEDICAL", medical),
        ("CROWD", crowd),
        ("THEFT", loitering)
    ]
    
    # Thresholds: 0.8+ CRITICAL | 0.6+ HIGH | 0.4+ MODERATE | 0.25+ LOW
    for cat_name, score in categories:
        if score >= 0.80:
            risk_level = get_max_severity(risk_level, "CRITICAL")
            if primary_incident == "NORMAL_ACTIVITY": primary_incident = cat_name
        elif score >= 0.60:
            risk_level = get_max_severity(risk_level, "HIGH")
            if primary_incident == "NORMAL_ACTIVITY": primary_incident = cat_name
        elif score >= 0.40:
            risk_level = get_max_severity(risk_level, "MODERATE")
            if primary_incident == "NORMAL_ACTIVITY": primary_incident = cat_name
        elif score >= 0.25:
            risk_level = get_max_severity(risk_level, "LOW")
            if primary_incident == "NORMAL_ACTIVITY": primary_incident = cat_name

    # Special logic for Weapons + Person
    if weapon > 0.5 and person > 0.5:
        risk_level = get_max_severity(risk_level, "CRITICAL")
        primary_incident = "WEAPON"

    # Stage 4: REAL RISK SCORING
    raw_risk_score = (
        fire * 45 +
        weapon * 35 +
        violence * 30 +
        accident * 35 +
        crowd * 15 +
        medical * 40 +
        loitering * 10
    )
    
    risk_score = min(100.0, raw_risk_score)
    
    # ALIGNMENT: Ensure the risk_score reflects the risk_level
    if risk_level == "CRITICAL":
        risk_score = max(risk_score, 85.0)
    elif risk_level == "HIGH":
        risk_score = max(risk_score, 65.0)
    elif risk_level == "MODERATE":
        risk_score = max(risk_score, 45.0)
    elif risk_level == "LOW":
        risk_score = max(risk_score, 25.0)
    elif risk_level == "SAFE" and risk_score > 20:
        # Prevent "Phantom" risks if no rules triggered
        risk_score = 15.0

    return risk_level, primary_incident, risk_score
