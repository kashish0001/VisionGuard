import asyncio
from typing import List, Optional
from fastapi import WebSocket

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        
        for conn in disconnected:
            self.disconnect(conn)

class DatasetManager:
    def __init__(self):
        self._active_dataset: str = "person_detection"
        self.available_datasets = [
            "person_detection",
            "fire_detection",
            "weapon_detection",
            "custom_uploaded_dataset"
        ]
        self.ws_manager = ConnectionManager()
        self._lock = asyncio.Lock()

    async def get_active_dataset(self) -> str:
        async with self._lock:
            return self._active_dataset

    async def set_active_dataset(self, dataset_name: str) -> bool:
        if dataset_name not in self.available_datasets:
            return False
            
        async with self._lock:
            self._active_dataset = dataset_name
            
        # Broadcast the change via WebSocket
        await self.ws_manager.broadcast({
            "event": "dataset_changed",
            "active_dataset": dataset_name
        })
        return True

    def list_available_datasets(self) -> List[str]:
        return self.available_datasets

# Global instance
dataset_manager = DatasetManager()
