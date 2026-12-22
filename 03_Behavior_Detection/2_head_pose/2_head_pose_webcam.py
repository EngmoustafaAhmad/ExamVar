
import cv2
import mediapipe as mp
import numpy as np
import time

from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "1_face_landmarks"
    / "face_landmarker.task"
)

CAMERA_ID = 0

MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# MediaPipe landmark indexes
LANDMARK_IDS = [
    1,      # Nose tip
    152,    # Chin
    263,    # Left eye outer corner
    33,     # Right eye outer corner
    287,    # Left mouth corner
    57      # Right mouth corner
]


# ==================================================
# 2. 3D FACE MODEL
# ==================================================

# Approximate 3D facial reference points.
# These correspond to LANDMARK_IDS above.

FACE_3D_MODEL = np.array([
    (0.0, 0.0, 0.0),          # Nose
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Left eye outer corner
    (225.0, 170.0, -135.0),   # Right eye outer corner
    (-150.0, -150.0, -125.0), # Left mouth corner
    (150.0, -150.0, -125.0)   # Right mouth corner
], dtype=np.float64)


# ==================================================
# 3. CAMERA PARAMETERS
# ==================================================

def create_camera_matrix(width, height):

    focal_length = width

    center = (
        width / 2,
        height / 2
    )

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion_coefficients = np.zeros(
        (4, 1),
        dtype=np.float64
    )

    return camera_matrix, distortion_coefficients


# ==================================================
# 4. EXTRACT 2D FACIAL LANDMARKS
# ==================================================

def extract_facial_points(face_landmarks, width, height):

    points_2d = []

    for landmark_id in LANDMARK_IDS:

        landmark = face_landmarks[landmark_id]

        x = landmark.x * width
        y = landmark.y * height

        points_2d.append((x, y))

    return np.array(
        points_2d,
        dtype=np.float64
    )


# ==================================================
# 5. HEAD POSE ESTIMATION
# ==================================================

def estimate_head_pose(
    face_landmarks,
    width,
    height,
    camera_matrix,
    distortion_coefficients
):

    points_2d = extract_facial_points(
        face_landmarks,
        width,
        height
    )

    success, rotation_vector, translation_vector = cv2.solvePnP(
        FACE_3D_MODEL,
        points_2d,
        camera_matrix,
        distortion_coefficients,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    # Convert rotation vector into rotation matrix
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    # Extract approximate Euler angles
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(
        rotation_matrix
    )

    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]

    return {
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "rotation_vector": rotation_vector,
        "translation_vector": translation_vector,
        "rotation_matrix": rotation_matrix
    }


# ==================================================
# 6. DRAW 3D HEAD ORIENTATION AXES
# ==================================================

def draw_head_axes(
    frame,
    rotation_vector,
    translation_vector,
    camera_matrix,
    distortion_coefficients,
    nose_point
):

    axis_length = 80

    axis_points = np.array([
        (axis_length, 0, 0),   # X axis
        (0, axis_length, 0),   # Y axis
        (0, 0, axis_length)   # Z axis
    ], dtype=np.float64)

    projected_points, _ = cv2.projectPoints(
        axis_points,
        rotation_vector,
        translation_vector,
        camera_matrix,
        distortion_coefficients
    )

    nose_x, nose_y = map(int, nose_point)

    x_axis = tuple(
        projected_points[0].ravel().astype(int)
    )

    y_axis = tuple(
        projected_points[1].ravel().astype(int)
    )

    z_axis = tuple(
        projected_points[2].ravel().astype(int)
    )

    # X axis: Red
    cv2.line(
        frame,
        (nose_x, nose_y),
        x_axis,
        (0, 0, 255),
        3
    )

    # Y axis: Green
    cv2.line(
        frame,
        (nose_x, nose_y),
        y_axis,
        (0, 255, 0),
        3
    )

    # Z axis: Blue
    cv2.line(
        frame,
        (nose_x, nose_y),
        z_axis,
        (255, 0, 0),
        3
    )


# ==================================================
# 7. DRAW FACIAL LANDMARKS
# ==================================================

def draw_landmarks(frame, face_landmarks):

    height, width, _ = frame.shape

    for landmark_id in LANDMARK_IDS:

        landmark = face_landmarks[landmark_id]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(
            frame,
            (x, y),
            4,
            (0, 255, 255),
            -1
        )


# ==================================================
# 8. DISPLAY HEAD POSE INFORMATION
# ==================================================

def display_pose(frame, pose):

    if pose is None:
        return

    pitch = pose["pitch"]
    yaw = pose["yaw"]
    roll = pose["roll"]

    cv2.putText(
        frame,
        f"Pitch: {pitch:.1f} deg",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Yaw: {yaw:.1f} deg",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Roll: {roll:.1f} deg",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


# ==================================================
# 9. MAIN
# ==================================================

def main():

    if not MODEL_PATH.exists():

        print("Face Landmarker model not found.")
        print(MODEL_PATH)
        return

    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():

        print("Could not open webcam.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("ExamVar - Head Pose Estimation")
    print("Press Q to exit.")

    previous_time = time.time()

    try:

        with mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(MODEL_PATH)
                ),

                running_mode=mp.tasks.vision.RunningMode.VIDEO,

                num_faces=1,

                min_face_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,

                min_face_presence_confidence=MIN_FACE_PRESENCE_CONFIDENCE,

                min_tracking_confidence=MIN_TRACKING_CONFIDENCE
            )
        ) as landmarker:

            while True:

                success, frame = camera.read()

                if not success:
                    print("Failed to read webcam frame.")
                    break

                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int(
                    time.monotonic() * 1000
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_count = len(result.face_landmarks)

                if face_count > 0:

                    # Use the first detected face
                    face_landmarks = result.face_landmarks[0]

                    draw_landmarks(
                        frame,
                        face_landmarks
                    )

                    camera_matrix, distortion_coefficients = (
                        create_camera_matrix(width, height)
                    )

                    pose = estimate_head_pose(
                        face_landmarks,
                        width,
                        height,
                        camera_matrix,
                        distortion_coefficients
                    )

                    if pose is not None:

                        display_pose(frame, pose)

                        nose = face_landmarks[1]

                        nose_point = (
                            nose.x * width,
                            nose.y * height
                        )

                        draw_head_axes(
                            frame,
                            pose["rotation_vector"],
                            pose["translation_vector"],
                            camera_matrix,
                            distortion_coefficients,
                            nose_point
                        )

                    cv2.putText(
                        frame,
                        "Face: Detected",
                        (20, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "Face: Not Detected",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                # FPS
                current_time = time.time()

                fps = 1.0 / max(
                    current_time - previous_time,
                    1e-6
                )

                previous_time = current_time

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "ExamVar - Head Pose Estimation",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("Head Pose experiment stopped.")


if __name__ == "__main__":
    main()
