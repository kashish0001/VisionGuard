import asyncio
import cv2
import os
import tempfile
from fastapi import WebSocket
from sqlalchemy.orm import Session
from .pipeline import analyze_image
from .. import schemas, crud
from ..database import SessionLocal
from ..core.dataset_manager import dataset_manager

class Simulator:
    def __init__(self):
        self.running = False
        self.camera_id = "cam-1"
        self.alert_connections = []

    async def connect_alert_ws(self, websocket: WebSocket):
        await websocket.accept()
        self.alert_connections.append(websocket)

    def disconnect_alert_ws(self, websocket: WebSocket):
        if websocket in self.alert_connections:
            self.alert_connections.remove(websocket)

    async def broadcast_alert(self, alert_data: dict):
        dead_connections = []
        for ws in self.alert_connections:
            try:
                await ws.send_json(alert_data)
            except Exception:
                dead_connections.append(ws)
        for ws in dead_connections:
            self.disconnect_alert_ws(ws)

    async def simulate_video(self, video_path: str):
        self.running = True
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            self.running = False
            return
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or fps != fps:
            fps = 30
            
        frame_interval = max(1, int(fps)) # Process 1 frame per sec
        frame_count = 0
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if frame_count % frame_interval == 0:
                    # Save frame to temp file
                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg").name
                    cv2.imwrite(temp_file, frame)
                    
                    # Get active dataset
                    active_ds = await dataset_manager.get_active_dataset()
                    
                    # Run analysis
                    results = analyze_image(temp_file, active_ds)
                    
                    if results["incident_type"] != "none" and results["incident_type"] != "normal" and results["incident_type"] != "person":
                        # Create incident
                        db = SessionLocal()
                        try:
                            alert_payload = "POLICE_AND_FIRE" if results["status"] == "HIGH_RISK" else None
                            incident_data = schemas.IncidentCreate(
                                image_path=temp_file,
                                person_detected=results["person_detected"],
                                fire_detected=results["fire_detected"],
                                weapon_detected=results["weapon_detected"],
                                risk_level=results["risk_level"],
                                incident_type=results["incident_type"],
                                confidence_score=results["confidence_score"],
                                risk_score=results["risk_score"],
                                status=results["status"],
                                explanation=results["explanation"],
                                camera_id=self.camera_id,
                                location="Simulated Location",
                                source_type="video",
                                recommended_action=results["recommended_action"],
                                alert=alert_payload
                            )
                            saved = crud.create_incident(db, incident_data)
                            
                            # Broadcast alert
                            alert = {
                                "alert_type": results["incident_type"],
                                "severity": results["status"].lower(),
                                "message": results["explanation"],
                                "timestamp": saved.timestamp.isoformat(),
                                "confidence": results["confidence_score"],
                                "risk_score": results["risk_score"],
                                "alert_payload": alert_payload
                            }
                            await self.broadcast_alert(alert)
                        finally:
                            db.close()
                    else:
                        # cleanup non-incident frames
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                            
                frame_count += 1
                await asyncio.sleep(1.0 / fps) # Simulate real-time playback speed
                
        finally:
            cap.release()
            self.running = False

simulator = Simulator()
