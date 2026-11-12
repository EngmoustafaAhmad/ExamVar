
import cv2
from ultralytics import YOLO

# Load the custom trained model
model = YOLO("runs/detect/examvar_yolo26/weights/best.pt")

# Choose your source:
source = 0                 # Webcam
# source = "test_video.mp4"  # Recorded video

results = model.predict(
    source=source,
    conf=0.25,
    imgsz=640,
    show=True,
    save=True
)

cv2.destroyAllWindows()