import cv2
from ultralytics import YOLO


def main():
    print("Loading YOLO model...")
    model = YOLO("yolo26n.pt")

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not open webcam.")
        return

    print("ExamVar detection started!")
    print("Press Q to exit.")

    while True:
        success, frame = camera.read()

        if not success:
            print("Failed to read camera frame.")
            break

        results = model.predict(
            source=frame,
            conf=0.25,
            classes=[0, 67],
            verbose=False
        )

        annotated_frame = results[0].plot()

        cv2.imshow(
            "ExamVar - YOLO Pretrained Detection",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

    print("Detection stopped.")


if __name__ == "__main__":
    main()