from sqlalchemy.orm import Session
from . import models, schemas

from sqlalchemy import func
from datetime import datetime, date

def create_incident(db: Session, incident: schemas.IncidentCreate):
    db_incident = models.Incident(
        image_path=incident.image_path,
        person_detected=incident.person_detected,
        fire_detected=incident.fire_detected,
        weapon_detected=incident.weapon_detected,
        risk_level=incident.risk_level,
        primary_incident=incident.primary_incident,
        incident_type=incident.incident_type,
        confidence_score=incident.confidence_score,
        risk_score=incident.risk_score,
        status=incident.status,
        explanation=incident.explanation,
        camera_id=incident.camera_id,
        location=incident.location,
        source_type=incident.source_type,
        recommended_action=incident.recommended_action,
        alert=incident.alert,
        thumbnail_path=incident.thumbnail_path,
        #risk_level=incident.risk_level,
        dispatch_action=incident.dispatch_action,
        persistence_score=incident.persistence_score,
        alert_dispatched=incident.alert_dispatched
    )
    print(f"DATABASE -> Saving incident: {incident.primary_incident} | Severity: {incident.status}")
    db.add(db_incident)
    db.commit()
    db.refresh(db_incident)
    print("DATABASE -> Incident committed successfully.")
    return db_incident

def get_incidents(db: Session, skip: int = 0, limit: int = 100):
    return db.query(models.Incident).order_by(models.Incident.timestamp.desc()).offset(skip).limit(limit).all()

def get_analytics_summary(db: Session) -> schemas.AnalyticsSummary:
    today = date.today()
    incidents_today = db.query(models.Incident).filter(func.date(models.Incident.timestamp) == today).all()
    
    total = len(incidents_today)
    fire = sum(1 for i in incidents_today if i.incident_type == "fire")
    violence = sum(1 for i in incidents_today if i.incident_type == "violence")
    theft = sum(1 for i in incidents_today if i.incident_type == "theft")
    
    # Active cameras from incidents
    active_cameras = len(set(i.camera_id for i in incidents_today))
    
    return schemas.AnalyticsSummary(
        total_incidents_today=total,
        fire_alerts=fire,
        violence_alerts=violence,
        theft_alerts=theft,
        active_cameras=active_cameras if active_cameras > 0 else 4, # Fallback to 4 for simulation
        avg_response_time_sec=120  # Simulated average response time
    )


def get_active_dataset(db: Session):
    dataset = db.query(models.ActiveDataset).first()
    if not dataset:
        dataset = models.ActiveDataset(dataset_name="person_detection")
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
    return dataset

def set_active_dataset(db: Session, dataset_name: str):
    dataset = db.query(models.ActiveDataset).first()
    if not dataset:
        dataset = models.ActiveDataset(dataset_name=dataset_name)
        db.add(dataset)
    else:
        dataset.dataset_name = dataset_name
    db.commit()
    db.refresh(dataset)
    return dataset
