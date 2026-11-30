
import cv2
from ultralytics import YOLO

# Load the trained ExamVar model
model = YOLO(
    r"..\runs\detect\examvar_yolo26-2\weights\best.pt"
)

# Webcam = 0
# Video = "test_video.mp4"
source = 0

results = model.predict(
    source=source,
    conf=0.25,
    imgsz=640,
    show=True,
    save=True,
    stream=True
)

for result in results:
    pass

cv2.destroyAllWindows()