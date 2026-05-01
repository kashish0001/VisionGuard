def generate_incident_report(primary_incident: str, severity: str) -> str:
    """Generate a human-readable description for an incident."""
    primary = primary_incident.upper()
    
    if primary == "FIRE":
        if severity == "CRITICAL":
            return "Severe fire outbreak detected with extreme intensity. Immediate fire brigade intervention required."
        if severity == "HIGH":
            return "Active fire detected. Evacuation and fire response team dispatched."
        return "Possible fire or smoke signal detected. Situation under monitoring."
        
    if primary == "VIOLENCE":
        if severity == "CRITICAL":
            return "Large scale physical altercation or riot in progress. Immediate police intervention required."
        if severity == "HIGH":
            return "Physical altercation detected. Security forces dispatched."
        return "Aggressive behavior detected. Situation monitored."
        
    if primary == "WEAPON":
        return f"{severity} threat: Weapon detected in scene. Potential armed threat. Police dispatched."
        
    if primary == "ACCIDENT":
        return "Road or industrial accident detected. Medical assistance and ambulance recommended."
        
    if primary == "CROWD":
        return "Significant crowd density detected. Possible stampede risk or public gathering."
        
    return "Environment scanned. No critical threats detected."
