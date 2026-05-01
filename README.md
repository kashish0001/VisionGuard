# VisionGuard AI — Lightweight Academic Project

This project has been heavily refactored for a lightweight, minimal-footprint local setup on Windows. 
All heavy machine learning frameworks (PyTorch, TensorFlow, Ultralytics) and enterprise technologies (Docker, Kubernetes, Redis Queues, WebSockets) have been **removed**.

The backend now relies solely on **OpenCV** heuristics (HOG, HSV filtering, and Contour analysis) to achieve functional detections while using minimal disk space.

## Folder Structure

```
visionguard/
├── backend/    
│   ├── app/                # FastAPI Application & OpenCV Pipelines
│   ├── requirements.txt    # Minimal dependencies
│   └── .env.example
├── frontend/               # Next.js 14 Dashboard
├── dataset/                # Folder for images
└── README.md
```

## Setup Instructions (Native Windows)

### 1. Database Setup
1. Open `psql -U postgres` and create the database:
   ```sql
   CREATE DATABASE visionguard;
   ```
*(Note: Ensure your PostgreSQL password is `password` or update `backend/app/database.py`)*

### 2. Backend Setup (FastAPI + OpenCV)
Open a terminal in the `backend/` folder:

```powershell
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
venv\Scripts\activate

# Install ultra-lightweight dependencies (no cache to save disk space)
pip install --no-cache-dir -r requirements.txt

# Start the FastAPI server
uvicorn app.main:app --reload --port 8000
```
*The API and Swagger Docs will be available at `http://localhost:8000/docs`.*

### 3. Frontend Setup (Next.js)
Open a new terminal in the `frontend/` folder:

```powershell
# Install dependencies
npm install

# Start the dashboard
npm run dev
```
*The dashboard will be available at `http://localhost:3000`.*

---

## Core API Endpoints
- **POST `/analyze-image`**: Upload an image file. It runs the OpenCV pipeline (Person, Fire, Weapon) and saves to PostgreSQL.
- **GET `/incidents`**: Fetch all recorded incidents.
- **GET `/health`**: Returns service status.
