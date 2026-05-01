from ultralytics import YOLO
from pathlib import Path

BASE_DIR = Path("d:/VisionGuard/backend")
WEIGHTS_DIR = BASE_DIR / "ml" / "weights"

configs = {
    "fire": "fire_model.pt",
    "violence": "violence_model.pt",
    "weapon": "weapon_model.pt",
    "accident": "accident_model.pt"
}

for k, v in configs.items():
    p = WEIGHTS_DIR / v
    if p.exists():
        model = YOLO(str(p))
        print(f"Model: {k} ({v})")
        print(f"  Classes: {model.names}")
    else:
        print(f"Model: {k} ({v}) - NOT FOUND")
