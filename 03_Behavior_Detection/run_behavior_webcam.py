
import cv2
import mediapipe as mp
import time
import json
import importlib.util

from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent

FACE_MODULE_PATH = (
    ROOT / "1_face_landmarks"
    / "1_face_landmarks_webcam.py"
)

HEAD_POSE_MODULE_PATH = (
    ROOT / "2_head_pose"
    / "2_head_pose_webcam.py"
)

DIRECTION_MODULE_PATH = (
    ROOT / "3_head_direction_classification"
    / "direction_classifier.py"
)

TEMPORAL_MODULE_PATH = (
    ROOT / "4_temporal_behavior"
    / "temporal_analyzer.py"
)

EVENT_MODULE_PATH = (
    ROOT / "5_behavior_events"
    / "behavior_event_detector.py"
)

WINDOW_NAME = "ExamVar - Multiple Face Behavior Monitoring"


# ==================================================
# 2. DYNAMIC MODULE LOADER
# ==================================================

def load_module(module_name, module_path):

    if not module_path.exists():
        raise FileNotFoundError(
            f"Module not found: {module_path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load module: {module_path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    print(f"[LOADED] {module_name}")

    return module


# ==================================================
# 3. LOAD EXPERIMENTS 1–5
# ==================================================

face_module = load_module(
    "face_landmarks_module",
    FACE_MODULE_PATH
)

head_pose = load_module(
    "head_pose_module",
    HEAD_POSE_MODULE_PATH
)

direction_module = load_module(
    "direction_module",
    DIRECTION_MODULE_PATH
)

temporal_module = load_module(
    "temporal_module",
    TEMPORAL_MODULE_PATH
)

event_module = load_module(
    "event_module",
    EVENT_MODULE_PATH
)


# ==================================================
# 4. CONFIGURATION
# ==================================================

MODEL_PATH = Path(face_module.MODEL_PATH)

CAMERA_ID = face_module.CAMERA_ID

MAX_FACES = 30

CALIBRATION_SAMPLES = 60

SUSTAINED_AWAY_THRESHOLD = 5.0
ANALYSIS_WINDOW = 60.0
REPEATED_AWAY_THRESHOLD = 3

MIN_FACE_DETECTION_CONFIDENCE = (
    head_pose.MIN_FACE_DETECTION_CONFIDENCE
)

MIN_FACE_PRESENCE_CONFIDENCE = (
    head_pose.MIN_FACE_PRESENCE_CONFIDENCE
)

MIN_TRACKING_CONFIDENCE = (
    head_pose.MIN_TRACKING_CONFIDENCE
)


# ==================================================
# 5. MULTIPLE STUDENT STATES
# ==================================================

student_states = {}


def create_student_state():

    classifier = direction_module.DirectionClassifier(

        calibration_samples=CALIBRATION_SAMPLES,

        yaw_enter_threshold=20.0,
        pitch_enter_threshold=15.0,

        yaw_exit_threshold=15.0,
        pitch_exit_threshold=10.0,

        yaw_positive_direction="Right",
        pitch_positive_direction="Down"
    )

    temporal_analyzer = (
        temporal_module.TemporalBehaviorAnalyzer(

            sustained_away_threshold=(
                SUSTAINED_AWAY_THRESHOLD
            ),

            analysis_window=ANALYSIS_WINDOW,

            repeated_away_threshold=(
                REPEATED_AWAY_THRESHOLD
            )
        )
    )

    return {
        "classifier": classifier,
        "temporal": temporal_analyzer
    }


# One shared event detector keeps event IDs unique.

event_detector = event_module.BehaviorEventDetector()


# ==================================================
# 6. DISPLAY HELPERS
# ==================================================

def draw_text(
    frame,
    text,
    position,
    color=(255, 255, 255),
    scale=0.6
):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA
    )


def draw_face_information(
    frame,
    face_landmarks,
    face_id,
    pose,
    classification,
    metrics,
    classifier,
    width,
    height
):

    # Calculate approximate face center.

    center_x = int(
        sum(point.x for point in face_landmarks)
        / len(face_landmarks) * width
    )

    center_y = int(
        sum(point.y for point in face_landmarks)
        / len(face_landmarks) * height
    )

    direction = classification["direction"]

    colors = {
        "Forward": (0, 255, 0),
        "Right": (255, 165, 0),
        "Left": (255, 165, 0),
        "Up": (255, 255, 0),
        "Down": (0, 165, 255),
        "Unknown": (0, 0, 255),
        "Calibrating": (0, 255, 255)
    }

    color = colors.get(
        direction,
        (255, 255, 255)
    )

    # Face label.

    draw_text(
        frame,
        f"Face {face_id}",
        (center_x - 35, center_y - 35),
        (0, 255, 255),
        0.65
    )

    # Direction label.

    draw_text(
        frame,
        direction,
        (center_x - 35, center_y - 10),
        color,
        0.55
    )

    # Head pose.

    if pose is not None:

        draw_text(
            frame,
            f"Y:{pose['yaw']:.0f} "
            f"P:{pose['pitch']:.0f}",
            (center_x - 35, center_y + 15),
            (255, 255, 255),
            0.45
        )

    # Calibration progress.

    if not classifier.is_calibrated:

        draw_text(
            frame,
            f"Calibrating: "
            f"{classifier.calibration_progress}/"
            f"{CALIBRATION_SAMPLES}",
            (center_x - 35, center_y + 40),
            (0, 255, 255),
            0.45
        )

    elif metrics is not None:

        draw_text(
            frame,
            f"Away: "
            f"{metrics['current_away_duration']:.1f}s",
            (center_x - 35, center_y + 40),
            (255, 255, 255),
            0.45
        )


# ==================================================
# 7. MAIN PIPELINE
# ==================================================

def main():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Face model not found: {MODEL_PATH}"
        )

    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():

        raise RuntimeError(
            "Could not open webcam."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\nExamVar - Multiple Face Behavior Monitoring")
    print("--------------------------------------------")
    print(f"Maximum faces: {MAX_FACES}")
    print("Each face has independent behavior analysis.")
    print("Look straight at the camera for calibration.")
    print("Press C to reset all calibration.")
    print("Press Q to quit.\n")

    start_time = time.monotonic()
    previous_time = time.time()

    last_timestamp_ms = -1

    try:

        # ------------------------------------------
        # MEDIAPIPE INITIALIZATION
        # ------------------------------------------

        options = mp.tasks.vision.FaceLandmarkerOptions(

            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),

            running_mode=mp.tasks.vision.RunningMode.VIDEO,

            num_faces=MAX_FACES,

            min_face_detection_confidence=(
                MIN_FACE_DETECTION_CONFIDENCE
            ),

            min_face_presence_confidence=(
                MIN_FACE_PRESENCE_CONFIDENCE
            ),

            min_tracking_confidence=(
                MIN_TRACKING_CONFIDENCE
            )
        )

        with mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                # ==================================
                # A. WEBCAM INPUT
                # ==================================

                success, frame = camera.read()

                if not success:

                    print("Failed to read webcam frame.")
                    break

                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                elapsed_seconds = (
                    time.monotonic() - start_time
                )

                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int(elapsed_seconds * 1000)
                )

                last_timestamp_ms = timestamp_ms

                # ==================================
                # B. EXPERIMENT 1: MULTIPLE FACE
                # LANDMARK DETECTION
                # ==================================

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_count = len(result.face_landmarks)

                # ==================================
                # C. PREPARE HEAD POSE CAMERA MATRIX
                # ==================================

                camera_matrix, distortion_coefficients = (
                    head_pose.create_camera_matrix(
                        width,
                        height
                    )
                )

                # ==================================
                # D. PROCESS EVERY DETECTED FACE
                # ==================================

                for face_index, face_landmarks in enumerate(
                    result.face_landmarks,
                    start=1
                ):

                    # Temporary face ID.
                    # This is NOT a permanent student ID.

                    face_id = face_index

                    # Create independent state.

                    if face_id not in student_states:

                        student_states[face_id] = (
                            create_student_state()
                        )

                        print(
                            f"[NEW FACE] Face {face_id}"
                        )

                    state = student_states[face_id]

                    classifier = state["classifier"]

                    temporal_analyzer = state["temporal"]

                    # ----------------------------------
                    # EXPERIMENT 1: DRAW LANDMARKS
                    # ----------------------------------

                    face_module.draw_landmarks(
                        frame,
                        face_landmarks,
                        face_id
                    )

                    # ----------------------------------
                    # EXPERIMENT 2: HEAD POSE
                    # ----------------------------------

                    pose = head_pose.estimate_head_pose(
                        face_landmarks,
                        width,
                        height,
                        camera_matrix,
                        distortion_coefficients
                    )

                    # Default classification.

                    classification = classifier.classify(
                        yaw=None,
                        pitch=None,
                        face_detected=False
                    )

                    metrics = None

                    if pose is not None:

                        nose = face_landmarks[1]

                        nose_point = (
                            nose.x * width,
                            nose.y * height
                        )

                        head_pose.draw_head_axes(
                            frame,
                            pose["rotation_vector"],
                            pose["translation_vector"],
                            camera_matrix,
                            distortion_coefficients,
                            nose_point
                        )

                        # ----------------------------------
                        # EXPERIMENT 3: CALIBRATION
                        # AND DIRECTION CLASSIFICATION
                        # ----------------------------------

                        if not classifier.is_calibrated:

                            classifier.add_calibration_sample(
                                pose["yaw"],
                                pose["pitch"]
                            )

                        classification = classifier.classify(
                            yaw=pose["yaw"],
                            pitch=pose["pitch"],
                            face_detected=True
                        )

                    # ----------------------------------
                    # EXPERIMENT 4: TEMPORAL ANALYSIS
                    # ----------------------------------

                    direction = classification["direction"]

                    metrics = temporal_analyzer.update(
                        direction,
                        timestamp=elapsed_seconds
                    )

                    # ----------------------------------
                    # EXPERIMENT 5: EVENT DETECTION
                    # ----------------------------------

                    generated_events = event_detector.process(

                        source_events=metrics["events"],

                        source="temporal_analysis",

                        student_id=f"Face-{face_id}"
                    )

                    for event in generated_events:

                        print("\n[NEW BEHAVIOR EVENT]")

                        print(
                            json.dumps(
                                event,
                                indent=4,
                                ensure_ascii=False
                            )
                        )

                    # ----------------------------------
                    # DRAW FACE INFORMATION
                    # ----------------------------------

                    draw_face_information(
                        frame,
                        face_landmarks,
                        face_id,
                        pose,
                        classification,
                        metrics,
                        classifier,
                        width,
                        height
                    )

                # ==================================
                # E. GENERAL INFORMATION
                # ==================================

                current_time = time.time()

                fps = 1.0 / max(
                    current_time - previous_time,
                    1e-6
                )

                previous_time = current_time

                draw_text(
                    frame,
                    f"Detected Faces: {face_count}/{MAX_FACES}",
                    (20, 35),
                    (255, 255, 0),
                    0.7
                )

                draw_text(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, 70),
                    (255, 255, 255),
                    0.65
                )

                # ==================================
                # F. DISPLAY
                # ==================================

                cv2.imshow(
                    WINDOW_NAME,
                    frame
                )

                # ==================================
                # G. KEYBOARD CONTROLS
                # ==================================

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):

                    student_states.clear()
                    event_detector.reset()

                    print("\nAll student states reset.")
                    print("Look straight at the camera.")

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("\n--------------------------------------------")
        print("Behavior monitoring stopped.")

        print(
            f"Total detected face states: "
            f"{len(student_states)}"
        )

        print(
            f"Total generated events: "
            f"{len(event_detector.get_events())}"
        )

        print("--------------------------------------------")


# ==================================================
# 8. ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
