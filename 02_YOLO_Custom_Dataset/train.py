
from ultralytics import YOLO

# Load pretrained YOLO26 Nano weights
model = YOLO("yolo26n.pt")

# Fine-tune using the ExamVar dataset
model.train(
    data="dataset/data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    name="examvar_yolo26"
)