from typing import Optional

def get_dispatch_action(incident_type: str, severity: str) -> Optional[str]:
    """
    Determines the appropriate dispatch team based on incident type and severity.
    Only dispatches for HIGH or CRITICAL severity.
    """
    if severity.upper() not in ["HIGH", "CRITICAL"]:
        return None
        
    mapping = {
        "FIRE": "FIRE_DEPARTMENT",
        "VIOLENCE": "POLICE",
        "WEAPON": "POLICE",
        "ACCIDENT": "AMBULANCE",
        "CROWD": "SECURITY",
        "THEFT": "SECURITY"
    }
    
    return mapping.get(incident_type.upper(), "SECURITY_TEAM")
