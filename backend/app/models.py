from sqlalchemy import Column, Integer, String, Boolean, DateTime, Float
from sqlalchemy.sql import func
from .database import Base

class Incident(Base):
    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    image_path = Column(String)
    person_detected = Column(Boolean, default=False)
    fire_detected = Column(Boolean, default=False)
    weapon_detected = Column(Boolean, default=False)
    risk_level = Column(String)  # LOW, MEDIUM, HIGH
    primary_incident = Column(String, default="SAFE")
    incident_type = Column(String, default="normal")
    confidence_score = Column(Float, default=0.0)
    risk_score = Column(Float, default=0.0) # 0-100
    status = Column(String, default="SAFE") # SAFE, MEDIUM_RISK, HIGH_RISK
    explanation = Column(String, default="No anomaly detected.")
    camera_id = Column(String, default="cam-1")
    location = Column(String, default="Unknown Location")
    source_type = Column(String, default="upload")
    recommended_action = Column(String, default="None")
    alert = Column(String, nullable=True)
    thumbnail_path = Column(String, nullable=True)
    
    # New Decision Engine Fields
    risk_level = Column(String, default="SAFE") 
    dispatch_action = Column(String, default="None")
    persistence_score = Column(Float, default=0.0)
    alert_dispatched = Column(Boolean, default=False)

class ActiveDataset(Base):
    __tablename__ = "active_dataset"

    id = Column(Integer, primary_key=True, index=True)
    dataset_name = Column(String, default="person_detection")
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
