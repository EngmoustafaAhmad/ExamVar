
import cv2
import mediapipe as mp
import time

from pathlib import Path


# -----------------------------------------------
# Configuration
# -----------------------------------------------

MODEL_PATH = Path(__file__).parent / "face_landmarker.task"

CAMERA_ID = 0

MAX_FACES = 30

MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5


# -----------------------------------------------
# MediaPipe Initialization
# -----------------------------------------------

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),

    running_mode=RunningMode.VIDEO,

    num_faces=MAX_FACES,

    min_face_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,
    min_face_presence_confidence=MIN_FACE_PRESENCE_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE
)


# -----------------------------------------------
# Drawing Function
# -----------------------------------------------

def draw_landmarks(frame, face_landmarks, face_id):

    height, width, _ = frame.shape

    x_coordinates = []
    y_coordinates = []

    for landmark in face_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(
            frame,
            (x, y),
            radius=1,
            color=(0, 255, 0),
            thickness=-1
        )

        x_coordinates.append(x)
        y_coordinates.append(y)

    # Calculate approximate face center

    center_x = sum(x_coordinates) // len(x_coordinates)
    center_y = sum(y_coordinates) // len(y_coordinates)

    # Display face number

    cv2.putText(
        frame,
        f"Face {face_id}",
        (center_x, center_y - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )


# -----------------------------------------------
# Main Function
# -----------------------------------------------

def main():

    if not MODEL_PATH.exists():

        print("Error: Face Landmarker model not found.")
        print(f"Expected path: {MODEL_PATH}")
        return

    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():

        print("Error: Could not open webcam.")
        return

    print("Starting Multiple Face Detection...")
    print(f"Maximum faces: {MAX_FACES}")
    print("Press Q to quit.")

    previous_time = time.time()
    last_timestamp_ms = -1

    try:

        with FaceLandmarker.create_from_options(options) as landmarker:

            while True:

                success, frame = camera.read()

                if not success:

                    print("Error: Failed to read webcam frame.")
                    break

                # Mirror webcam image

                frame = cv2.flip(frame, 1)

                # Convert BGR -> RGB

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Create MediaPipe image

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # Timestamp in milliseconds

                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int(time.monotonic() * 1000)
                )

                last_timestamp_ms = timestamp_ms

                # Run Face Landmarker

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # -----------------------------------
                # Multiple Face Detection Results
                # -----------------------------------

                face_count = len(result.face_landmarks)

                for index, face_landmarks in enumerate(
                    result.face_landmarks,
                    start=1
                ):

                    draw_landmarks(
                        frame,
                        face_landmarks,
                        index
                    )

                if face_count > 0:

                    status = "Face Detected"
                    color = (0, 255, 0)

                else:

                    status = "No Face Detected"
                    color = (0, 0, 255)

                # -----------------------------------
                # FPS Calculation
                # -----------------------------------

                current_time = time.time()

                fps = 1.0 / max(
                    current_time - previous_time,
                    1e-6
                )

                previous_time = current_time

                # -----------------------------------
                # Display Information
                # -----------------------------------

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Faces: {face_count}/{MAX_FACES}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Display frame

                cv2.imshow(
                    "ExamVar - Multiple Face Detection",
                    frame
                )

                # Exit with Q

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("Multiple Face Detection stopped.")


if __name__ == "__main__":
    main()
