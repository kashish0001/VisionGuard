from typing import Dict

def generate_explanation(incident_type: str, severity: str, signals: Dict[str, float]) -> Dict[str, str]:
    """
    Generates human-readable explanations based on incident type and severity.
    """
    
    # Defaults
    explanation = "System monitoring active. No immediate threats detected."
    recommended_action = "Continue standard monitoring."
    
    mapping = {
        "FIRE": {
            "CRITICAL": {
                "desc": "Large flames detected in the scene. Fire intensity exceeds safety threshold.",
                "danger": "Extreme risk to life and property from uncontrollable fire spread.",
                "action": "Immediate fire department dispatch recommended."
            },
            "HIGH": {
                "desc": "Localized fire or significant heat signature detected.",
                "danger": "Potential for rapid fire escalation and structural damage.",
                "action": "Deploy fire suppression team and alert occupants."
            }
        },
        "VIOLENCE": {
            "CRITICAL": {
                "desc": "Physical aggression detected between individuals with presence of weapon.",
                "danger": "High risk of severe bodily harm or fatal injury.",
                "action": "Police dispatch recommended immediately."
            },
            "HIGH": {
                "desc": "Physical altercation or aggressive behavior detected.",
                "danger": "Escalation to serious violence is likely.",
                "action": "Dispatch security personnel and notify law enforcement."
            },
            "MODERATE": {
                "desc": "Aggressive posturing or minor physical contact detected.",
                "danger": "Disturbance may escalate if not de-escalated.",
                "action": "Security monitoring should be heightened."
            }
        },
        "WEAPON": {
            "CRITICAL": {
                "desc": "Individual brandishing a weapon in a populated area.",
                "danger": "Immediate threat of an active shooter or armed assault scenario.",
                "action": "Activate emergency lockdown and dispatch police."
            },
            "HIGH": {
                "desc": "Possible firearm or blade detected in a person's possession.",
                "danger": "High risk of armed conflict or injury.",
                "action": "Dispatch armed response and notify police."
            }
        },
        "ACCIDENT": {
            "CRITICAL": {
                "desc": "High-impact vehicle collision detected with suspected injuries.",
                "danger": "Risk to life and potential for secondary accidents or traffic blockage.",
                "action": "Dispatch ambulance and police to the scene."
            },
            "HIGH": {
                "desc": "Vehicle accident or significant collision detected.",
                "danger": "Risk of injury and property damage.",
                "action": "Dispatch emergency services for assessment."
            }
        },
        "THEFT": {
            "HIGH": {
                "desc": "Suspicious activity detected near assets with potential weapon involvement.",
                "danger": "Direct threat to property and potential for armed robbery.",
                "action": "Dispatch security and alert police."
            },
            "MODERATE": {
                "desc": "Prolonged loitering in restricted area with suspicious movements.",
                "danger": "Indicators of potential shoplifting or unauthorized asset removal.",
                "action": "Security should investigate the individual."
            }
        },
        "CROWD": {
            "HIGH": {
                "desc": "Crowd density has reached a dangerous threshold.",
                "danger": "Risk of crush injuries, stampedes, and loss of crowd control.",
                "action": "Dispatch security for crowd management and open additional exits."
            }
        }
    }
    
    inc = incident_type.upper()
    sev = severity.upper()
    
    if inc in mapping and sev in mapping[inc]:
        data = mapping[inc][sev]
        explanation = f"{data['desc']} {data['danger']}"
        recommended_action = data['action']
    elif sev == "SAFE":
        explanation = "Environment is stable. No anomalies detected."
        recommended_action = "Standard monitoring protocols in effect."
        
    return {
        "explanation": explanation,
        "recommended_action": recommended_action
    }
