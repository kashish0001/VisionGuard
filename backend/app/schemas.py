from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List

class IncidentBase(BaseModel):
    image_path: str
    person_detected: bool = False
    fire_detected: bool = False
    weapon_detected: bool = False
    primary_incident: str = "SAFE"
    incident_type: str = "normal"
    confidence_score: float = 0.0
    risk_score: float = 0.0
    status: str = "SAFE"
    explanation: str = "No anomaly detected."
    camera_id: str = "cam-1"
    location: str = "Unknown Location"
    source_type: str = "upload"
    recommended_action: str = "None"
    alert: Optional[str] = None
    thumbnail_path: Optional[str] = None
    risk_level: str = "SAFE"
    dispatch_action: str = "None"
    persistence_score: float = 0.0
    alert_dispatched: bool = False
    signals: Optional[dict] = None

class IncidentCreate(IncidentBase):
    pass

class FrameData(BaseModel):
    image: str

class AnalysisResponse(BaseModel):
    id: str
    image_path: str
    risk_level: str
    risk_score: float
    primary_incident: str
    explanation: str
    recommended_action: str
    dispatch_action: str
    confidence_score: float
    timestamp: str

class IncidentResponse(IncidentBase):
    id: str
    timestamp: datetime
    preview_detections: Optional[List[dict]] = None

    class Config:
        from_attributes = True

class DatasetSwitch(BaseModel):
    dataset: str

class DatasetResponse(BaseModel):
    active_dataset: str
    updated_at: Optional[datetime] = None

class AnalyticsSummary(BaseModel):
    total_incidents_today: int
    fire_alerts: int
    violence_alerts: int
    theft_alerts: int
    active_cameras: int
    avg_response_time_sec: int
