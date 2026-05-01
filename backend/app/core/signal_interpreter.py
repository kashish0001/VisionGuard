from typing import Dict, List

def interpret_signals(signals: Dict[str, float]) -> List[str]:
    """
    Convert raw model signals (0-1) into semantic human-readable observations.
    """
    observations = []
    
    thresholds = {
        "fire": 0.65,
        "weapon": 0.7,
        "violence": 0.7,
        "crowd": 0.75,
        "loitering": 0.65,
        "intrusion": 0.65,
        "accident": 0.7
    }
    
    mapping = {
        "fire": "Visible flames detected",
        "weapon": "Possible weapon detected",
        "violence": "Physical aggression detected",
        "crowd": "Crowd density high",
        "loitering": "Person idle for long duration",
        "intrusion": "Unauthorized entry detected",
        "accident": "Vehicle accident detected"
    }
    
    for signal, value in signals.items():
        if signal in thresholds and value > thresholds[signal]:
            observations.append(mapping.get(signal, f"Signal {signal} high"))
            
    return observations
