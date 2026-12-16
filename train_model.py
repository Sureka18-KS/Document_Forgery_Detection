from ultralytics import YOLO
from pathlib import Path

# Dataset configuration
DATA_YAML = Path(
    "Document Forgery detection.v48i.yolov8/data.yaml"
)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Train model
results = model.train(
    data=str(DATA_YAML),
    epochs=30,
    imgsz=640,
    batch=8,
    project="model",
    name="document_forgery"
)

print("Training completed!")