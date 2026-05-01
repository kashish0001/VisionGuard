import os
import shutil
import uuid
import base64
import tempfile
from datetime import datetime
from fastapi import FastAPI, Depends, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.responses import FileResponse
from fpdf import FPDF
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from . import models, schemas, crud
from .database import engine, Base, SessionLocal, get_db
from .detection.pipeline import analyze_image, analyze_video
from .core.dataset_manager import dataset_manager
from .detection.simulation import simulator
from .core.decision_engine import IncidentDecisionEngine

# Persistent engine for live webcam
live_engine = IncidentDecisionEngine(window_size=30)
# Create database tables
Base.metadata.create_all(bind=engine)

app = FastAPI(title="VisionGuard Lightweight API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
TEMP_FRAMES_DIR = "temp_frames"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TEMP_FRAMES_DIR, exist_ok=True)

@app.on_event("startup")
async def startup_event():
    # Load active dataset from DB on startup
    db = SessionLocal()
    try:
        active_ds = crud.get_active_dataset(db)
        if active_ds:
            await dataset_manager.set_active_dataset(active_ds.dataset_name)
    finally:
        db.close()

@app.post("/analyze-image", response_model=schemas.IncidentResponse)
async def analyze_image_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Accept image upload, run real AI detection pipeline, and save incident to DB.
    """
    file_path = f"uploads/{file.filename}"
    abs_file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    # Save uploaded file
    try:
        with open(abs_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
        
    # Run Real AI Detection Pipeline
    try:
        print(f"PIPELINE -> Starting analysis for {file.filename}")
        is_video = file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
        
        if is_video:
            upload_engine = IncidentDecisionEngine(window_size=1) 
            results = analyze_video(abs_file_path, upload_engine)
        else:
            results = analyze_image(abs_file_path)
            
    except Exception as e:
        print(f"PIPELINE ERROR -> {e}")
        # Graceful fallback for total pipeline failure
        results = {
            "risk_level": "SAFE",
            "risk_score": 0.0,
            "primary_incident": "ERROR",
            "explanation": f"Pipeline failure: {str(e)}",
            "dispatch_action": "No emergency dispatch required."
        }
        
    # Guarantee required fields for schema
    final_response = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now(),
        "image_path": file_path,
        "risk_level": results.get("risk_level", "SAFE"),
        "risk_score": float(results.get("risk_score", 0.0)),
        "primary_incident": results.get("primary_incident", "NORMAL_ACTIVITY"),
        "status": results.get("status", results.get("risk_level", "SAFE")),
        "explanation": results.get("explanation", "Detection completed with fallback reasoning."),
        "dispatch_action": results.get("dispatch_action") or "No emergency dispatch required.",
        "person_detected": results.get("person_detected", False),
        "fire_detected": results.get("fire_detected", False),
        "weapon_detected": results.get("weapon_detected", False),
        "preview_detections": results.get("preview_detections", []),
        "recommended_action": results.get("recommended_action", "Continue standard monitoring."),
        "camera_id": "upload",
        "location": "Uploaded Source",
        "source_type": "upload"
    }

    # Save to Database if HIGH or CRITICAL
    if final_response["risk_level"] in ["HIGH", "CRITICAL"]:
        try:
            # Prepare data for DB (must use IncidentCreate schema)
            incident_data = schemas.IncidentCreate(**final_response)
            saved_incident = crud.create_incident(db, incident_data)
            final_response["id"] = str(saved_incident.id)
            final_response["timestamp"] = saved_incident.timestamp
        except Exception as e:
            print(f"DB ERROR -> Failed to save incident: {e}")

    print(f"PIPELINE -> Final Response Object: {final_response['risk_level']} | ID: {final_response['id']}")
    return final_response

@app.post("/analyze-video", response_model=schemas.IncidentResponse)
async def analyze_video_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Convenience alias for analyze-image to handle video uploads specifically."""
    return await analyze_image_endpoint(file, db)

@app.post("/analyze-frame", response_model=schemas.AnalysisResponse)
async def analyze_frame_endpoint(payload: schemas.FrameData, db: Session = Depends(get_db)):
    """
    Bulletproof real-time frame analysis with base64 decoding and defensive logic.
    """
    print(f"DEBUG -> Frame received at {datetime.now()}")
    
    # Step 1: Validate Request
    if not payload.image:
        print("DEBUG ERROR -> Empty payload image")
        raise HTTPException(status_code=400, detail="Empty image payload")

    # Step 2: Decode Base64 Safely
    try:
        if "," in payload.image:
            base64_data = payload.image.split(",")[1]
        else:
            base64_data = payload.image
            
        image_bytes = base64.b64decode(base64_data)
        print("DEBUG -> Base64 decoded successfully")
    except Exception as e:
        print(f"DEBUG ERROR -> Base64 decode failed: {e}")
        raise HTTPException(status_code=400, detail="Invalid base64 encoding")

    # Step 3: Save Temp Image
    frame_id = str(uuid.uuid4())
    temp_path = os.path.join(TEMP_FRAMES_DIR, f"frame_{frame_id}.jpg")
    try:
        with open(temp_path, "wb") as f:
            f.write(image_bytes)
        print(f"DEBUG -> Temp image saved: {temp_path}")
    except Exception as e:
        print(f"DEBUG ERROR -> File write failed: {e}")
        raise HTTPException(status_code=500, detail="Storage failure")

    # Step 4: Call Pipeline
    try:
        print("DEBUG -> Pipeline started")
        raw_results = analyze_image(temp_path)
        
        # Feed into temporal reasoning engine
        live_engine.add_signals(raw_results["signals"])
        results = live_engine.process_decision(source_type="webcam")
        print(f"DEBUG -> Pipeline result: {results['risk_level']}")
        
        # Hard Test Fallback (If requested/needed for verification)
        if results.get("risk_level") == "SAFE" and raw_results.get("risk_level") == "SAFE" and os.getenv("FORCE_INCIDENT_TEST") == "true":
             results["risk_level"] = "HIGH"
             results["primary_incident"] = "TEST_INCIDENT"
             results["explanation"] = "FORCE_INCIDENT_TEST mode enabled."

    except Exception as e:
        print(f"PIPELINE CRASH -> {e}")
        # Safe Fallback with Valid Schema
        results = {
            "risk_level": "SAFE",
            "risk_score": 0.0,
            "primary_incident": "SYSTEM_ERROR",
            "explanation": f"Analyst engine error: {str(e)}",
            "recommended_action": "System restart recommended.",
            "dispatch_action": "No dispatch required",
            "confidence_score": 0.0
        }

    # Step 5: Guarantee Valid Response Schema
    final_response = {
        "id": frame_id,
        "image_path": temp_path,
        "risk_level": str(results.get("risk_level", "SAFE")),
        "risk_score": float(results.get("risk_score", 0.0)),
        "primary_incident": str(results.get("primary_incident", "NORMAL_ACTIVITY")),
        "explanation": str(results.get("explanation", "Monitoring in progress.")),
        "recommended_action": str(results.get("recommended_action", "Maintain surveillance.")),
        "dispatch_action": str(results.get("dispatch_action", "No dispatch required")),
        "confidence_score": float(results.get("confidence_score", 0.0)),
        "timestamp": datetime.now().isoformat()
    }

    # Optional: Clean up temp frame if SAFE
    if final_response["risk_level"] == "SAFE":
        try:
            os.remove(temp_path)
        except:
            pass
            
    # Save to Database if HIGH/CRITICAL (Webcam specific)
    if final_response["risk_level"] in ["HIGH", "CRITICAL"]:
        try:
             # Map AnalysisResponse fields to IncidentCreate
             incident_data = schemas.IncidentCreate(
                 image_path=final_response["image_path"],
                 risk_level=final_response["risk_level"],
                 risk_score=final_response["risk_score"],
                 primary_incident=final_response["primary_incident"],
                 explanation=final_response["explanation"],
                 recommended_action=final_response["recommended_action"],
                 dispatch_action=final_response["dispatch_action"],
                 confidence_score=final_response["confidence_score"],
                 status=final_response["risk_level"],
                 camera_id="webcam-01",
                 location="Live Office",
                 source_type="webcam"
             )
             crud.create_incident(db, incident_data)
        except Exception as e:
            print(f"DEBUG -> DB Save skipped: {e}")

    return final_response

@app.get("/debug/test-fire", response_model=schemas.IncidentResponse)
async def test_fire_pipeline(db: Session = Depends(get_db)):
    """Simulate a fire signal."""
    final_response = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now(),
        "image_path": "debug_fire.jpg",
        "risk_level": "CRITICAL",
        "risk_score": 85.0,
        "primary_incident": "FIRE",
        "status": "CRITICAL",
        "explanation": "Simulated fire detection.",
        "dispatch_action": "FIRE_DEPARTMENT",
        "recommended_action": "Dispatch Fire Department",
        "camera_id": "debug-cam",
        "location": "Lab Test",
        "source_type": "debug"
    }
    incident_data = schemas.IncidentCreate(**final_response)
    saved = crud.create_incident(db, incident_data)
    final_response["id"] = str(saved.id)
    return final_response

@app.get("/incidents", response_model=list[schemas.IncidentResponse])
async def get_incidents_endpoint(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return crud.get_incidents(db, skip=skip, limit=limit)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.3.0 (Real-time Optimized)"}

@app.post("/dataset/switch", response_model=schemas.DatasetResponse)
async def switch_dataset(payload: schemas.DatasetSwitch, db: Session = Depends(get_db)):
    success = await dataset_manager.set_active_dataset(payload.dataset)
    if not success:
        raise HTTPException(status_code=400, detail="Invalid dataset name")
    updated_ds = crud.set_active_dataset(db, payload.dataset)
    return schemas.DatasetResponse(active_dataset=updated_ds.dataset_name, updated_at=updated_ds.updated_at)

@app.get("/dataset/active", response_model=schemas.DatasetResponse)
async def get_active_dataset(db: Session = Depends(get_db)):
    active_ds = crud.get_active_dataset(db)
    return schemas.DatasetResponse(active_dataset=active_ds.dataset_name, updated_at=active_ds.updated_at)

@app.get("/dataset/list")
async def list_datasets():
    return {"datasets": dataset_manager.list_available_datasets()}

@app.websocket("/ws/dataset")
async def websocket_dataset_endpoint(websocket: WebSocket):
    await dataset_manager.ws_manager.connect(websocket)
    try:
        current_ds = await dataset_manager.get_active_dataset()
        await websocket.send_json({"event": "dataset_changed", "active_dataset": current_ds})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        dataset_manager.ws_manager.disconnect(websocket)

@app.websocket("/ws/alerts")
async def websocket_alerts_endpoint(websocket: WebSocket):
    await simulator.connect_alert_ws(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        simulator.disconnect_alert_ws(websocket)

@app.get("/analytics/summary", response_model=schemas.AnalyticsSummary)
async def get_analytics_summary(db: Session = Depends(get_db)):
    return crud.get_analytics_summary(db)

@app.get("/export/report")
async def export_report(db: Session = Depends(get_db)):
    incidents = crud.get_incidents(db, limit=50)
    summary = crud.get_analytics_summary(db)
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, "VisionGuard AI - Security Report", ln=True, align='C')
    report_path = os.path.join(UPLOAD_DIR, "visionguard_report.pdf")
    pdf.output(report_path)
    return FileResponse(path=report_path, filename="visionguard_report.pdf", media_type="application/pdf")
