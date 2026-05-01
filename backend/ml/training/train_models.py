import os
import shutil
import zipfile
import time
import threading
from pathlib import Path
from ultralytics import YOLO

# Define paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
WEIGHTS_DIR = BASE_DIR / "weights"
MODELS_DIR = BASE_DIR / "models"

# Ensure directories exist
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset mapping as requested
DATASETS = {
    "fire_model.pt": "phylake1337/fire-dataset",
    "violence_model.pt": "mohamedmustafa/real-life-violence-situations-dataset",
    "weapon_model.pt": "andrewmvd/weapon-detection"
}

# Define models and their training parameters
MODELS_CONFIG = {
    "fire_model.pt": {
        "task": "detect",
        "epochs": 20,
        "imgsz": 640,
        "device": "cpu"
    },
    "violence_model.pt": {
        "task": "detect",
        "epochs": 20,
        "imgsz": 640,
        "device": "cpu"
    },
    "weapon_model.pt": {
        "task": "detect",
        "epochs": 20,
        "imgsz": 640,
        "device": "cpu"
    }
}

def download_dataset(dataset_slug: str, extract_dir: Path, max_retries: int = 3, timeout: int = 600):
    """Downloads and extracts a Kaggle dataset if not already present with retries and timeout."""
    print("Checking dataset cache...")
    
    # Check if dataset already exists
    if extract_dir.exists() and any(extract_dir.iterdir()):
        print(f"Dataset already exists → skipping download")
        return True

    print(f"Downloading dataset if missing: {dataset_slug}...")
    extract_dir.mkdir(parents=True, exist_ok=True)

    success = False
    
    def download_worker():
        nonlocal success
        try:
            import kaggle
            from kaggle.rest import ApiException
            kaggle.api.dataset_download_cli(dataset_slug, path=str(extract_dir), unzip=True)
            success = True
        except ImportError:
            print("kaggle library not installed. pip install kaggle")
            success = False
        except Exception as e:
            print(f"Kaggle API Error: {e}")
            success = False

    for attempt in range(1, max_retries + 1):
        print(f"Attempt {attempt}/{max_retries} for {dataset_slug}...")
        thread = threading.Thread(target=download_worker, daemon=True)
        thread.start()
        thread.join(timeout=timeout)

        if thread.is_alive():
            print(f"⚠️ Timeout reached for {dataset_slug} after {timeout}s.")
            # Note: Thread continues in background because it's hard to kill
            continue

        if success:
            print(f"Extracting dataset... Ready for training.")
            return True
        
        if attempt < max_retries:
            print(f"Retrying download in 5s...")
            time.sleep(5)

    print(f"❌ Failed to download {dataset_slug} after {max_retries} attempts.")
    return False

def generate_mock_weights():
    """Generates placeholder weights by copying base yolov8n if training fails or is skipped."""
    print("\nEnsuring all model weights exist (using base yolov8n as placeholder for missing ones)...")
    base_model = YOLO("yolov8n.pt")
    for model_name in MODELS_CONFIG.keys():
        weight_path = WEIGHTS_DIR / model_name
        if not weight_path.exists():
            base_model.save(str(weight_path))
            print(f"Created placeholder for {model_name}")

def train_all():
    print("🚀 Starting VisionGuard ML Training Pipeline")
    print(f"Target Directory: {WEIGHTS_DIR}")
    
    for model_name, config in MODELS_CONFIG.items():
        print(f"\n[MODEL: {model_name}]")
        
        # New folder structure: ml/datasets/fire/ etc.
        dataset_name = model_name.split("_")[0]
        dataset_dir = DATASETS_DIR / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_slug = DATASETS.get(model_name)
        if not dataset_slug:
            print(f"⚠️ No dataset mapping found for {model_name}. Skipping.")
            continue

        success = download_dataset(dataset_slug, dataset_dir)
        
        if not success:
            print(f"⚠️ Skipping real training for {model_name} (Dataset unavailable)")
            continue
            
        # Look for data.yaml in the downloaded dataset
        yaml_files = list(dataset_dir.glob("**/*.yaml"))
        if not yaml_files:
            print(f"❌ No data.yaml found for {model_name}. Skipping training.")
            continue
            
        data_yaml = str(yaml_files[0])
        
        try:
            print(f"🔨 Training {model_name} for {config['epochs']} epochs...")
            model = YOLO("yolov8n.pt")
            results = model.train(
                data=data_yaml,
                epochs=config["epochs"],
                imgsz=config["imgsz"],
                device=config["device"],
                project=str(BASE_DIR / "runs"),
                name=model_name.replace(".pt", "")
            )
            
            # Save the best weights
            best_weight = Path(results.save_dir) / "weights" / "best.pt"
            if best_weight.exists():
                shutil.copy(best_weight, WEIGHTS_DIR / model_name)
                print(f"✅ Saved trained model to {WEIGHTS_DIR / model_name}")
            else:
                print(f"⚠️ Training completed but best.pt not found for {model_name}")
                
        except Exception as e:
            print(f"❌ Error training {model_name}: {e}")

    # Ensure all models have at least placeholder weights so backend doesn't crash
    generate_mock_weights()
    print("\n✨ ML Pipeline Training Task Completed.")

if __name__ == "__main__":
    train_all()


if __name__ == "__main__":
    train_all()
