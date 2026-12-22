
import cv2
import time
import importlib.util

from pathlib import Path
from collections import deque

from temporal_analyzer import TemporalBehaviorAnalyzer


# ==================================================
# 1. LOAD EXPERIMENT 2
# ==================================================

def load_head_pose_module():

    behavior_root = Path(__file__).resolve().parents[1]

    module_path = (
        behavior_root
        / "2_head_pose"
        / "2_head_pose_webcam.py"
    )

    if not module_path.exists():
        raise FileNotFoundError(
            f"Head pose module not found: {module_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "head_pose_module",
        module_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Could not load head pose module."
        )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


head_pose = load_head_pose_module()


# ==================================================
# 2. LOAD EXPERIMENT 3
# ==================================================

behavior_root = Path(__file__).resolve().parents[1]

direction_folder = (
    behavior_root / "3_head_direction_classification"
)

import sys

if str(direction_folder) not in sys.path:
    sys.path.insert(0, str(direction_folder))

from direction_classifier import DirectionClassifier


# ==================================================
# 3. CONFIGURATION
# ==================================================

CAMERA_ID = head_pose.CAMERA_ID

MODEL_PATH = head_pose.MODEL_PATH

CALIBRATION_SAMPLES = 60

SUSTAINED_AWAY_THRESHOLD = 5.0

ANALYSIS_WINDOW = 60.0

REPEATED_AWAY_THRESHOLD = 3

DIRECTION_CHANGE_WINDOW = 60.0

DISPLAY_LANDMARKS = True

DISPLAY_HEAD_AXES = True


# ==================================================
# 4. INITIALIZE CLASSIFIERS
# ==================================================

direction_classifier = DirectionClassifier(
    calibration_samples=CALIBRATION_SAMPLES,

    yaw_enter_threshold=20.0,
    pitch_enter_threshold=15.0,

    yaw_exit_threshold=15.0,
    pitch_exit_threshold=10.0,

    yaw_positive_direction="Right",
    pitch_positive_direction="Down"
)


temporal_analyzer = TemporalBehaviorAnalyzer(
    sustained_away_threshold=SUSTAINED_AWAY_THRESHOLD,

    analysis_window=ANALYSIS_WINDOW,

    repeated_away_threshold=REPEATED_AWAY_THRESHOLD,

    direction_change_window=DIRECTION_CHANGE_WINDOW
)


# ==================================================
# 5. DISPLAY HELPERS
# ==================================================

def draw_text(
    frame,
    text,
    position,
    color=(255, 255, 255),
    scale=0.65,
    thickness=2
):

    cv2.putText(
        frame,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_dashboard(
    frame,
    direction,
    metrics,
    classifier,
    fps,
    face_detected
):

    height, width, _ = frame.shape

    # ------------------------------------------
    # Main status
    # ------------------------------------------

    if not face_detected:
        status = "FACE NOT DETECTED"
        status_color = (0, 0, 255)

    elif not classifier.is_calibrated:
        status = "CALIBRATING"
        status_color = (0, 255, 255)

    elif direction == "Forward":
        status = "NORMAL"
        status_color = (0, 255, 0)

    else:
        status = "HEAD AWAY FROM FORWARD"
        status_color = (0, 165, 255)

    # ------------------------------------------
    # Dashboard background
    # ------------------------------------------

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (390, 390),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.65,
        frame,
        0.35,
        0,
        frame
    )

    # ------------------------------------------
    # Status
    # ------------------------------------------

    draw_text(
        frame,
        f"STATUS: {status}",
        (25, 40),
        status_color,
        0.65
    )

    # ------------------------------------------
    # Calibration
    # ------------------------------------------

    if not classifier.is_calibrated:

        progress = classifier.calibration_progress

        draw_text(
            frame,
            f"Calibration: {progress * 100:.1f}%",
            (25, 80),
            (0, 255, 255)
        )

        draw_text(
            frame,
            "Look straight at the camera",
            (25, 115),
            (255, 255, 255),
            0.55
        )

    else:

        draw_text(
            frame,
            f"Direction: {direction}",
            (25, 80),
            (0, 255, 255)
        )

    # ------------------------------------------
    # Temporal metrics
    # ------------------------------------------

    draw_text(
        frame,
        f"Current Away: {metrics['current_away_duration']:.1f}s",
        (25, 150)
    )

    draw_text(
        frame,
        f"Current Direction: {metrics['current_direction_duration']:.1f}s",
        (25, 185)
    )

    draw_text(
        frame,
        f"Away Episodes: {metrics['away_episodes_in_window']}",
        (25, 220)
    )

    draw_text(
        frame,
        f"Direction Changes: {metrics['direction_changes_per_window']}",
        (25, 255)
    )

    draw_text(
        frame,
        f"Longest Away: {metrics['longest_away_duration']:.1f}s",
        (25, 290)
    )

    draw_text(
        frame,
        f"Last Completed: {metrics['last_completed_away_duration']:.1f}s",
        (25, 325)
    )

    draw_text(
        frame,
        f"FPS: {fps:.1f}",
        (25, 360),
        (255, 255, 0)
    )


def display_events(frame, events):

    height, width, _ = frame.shape

    y = height - 80

    for event in events:

        event_type = event["type"]

        if event_type == "sustained_looking_away":

            message = (
                f"SUSTAINED AWAY: "
                f"{event['direction']} "
                f"({event['duration']}s)"
            )

        elif event_type == "repeated_looking_away":

            message = (
                f"REPEATED LOOKING AWAY: "
                f"{event['episode_count']} episodes"
            )

        else:
            message = event_type

        draw_text(
            frame,
            message,
            (20, y),
            (0, 0, 255),
            0.7,
            2
        )

        y += 30


# ==================================================
# 6. MAIN WEBCAM FUNCTION
# ==================================================

def main():

    if not MODEL_PATH.exists():

        print("ERROR: Face Landmarker model not found.")
        print(f"Expected location: {MODEL_PATH}")

        return

    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():

        print("ERROR: Could not open webcam.")

        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("=" * 55)
    print("EXAMVAR - TEMPORAL BEHAVIOR ANALYSIS")
    print("=" * 55)

    print("Press Q to quit.")
    print("Press R to reset calibration and temporal metrics.")
    print("Look straight at the camera during calibration.")
    print("=" * 55)

    mp = head_pose.mp

    options = mp.tasks.vision.FaceLandmarkerOptions(

        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=mp.tasks.vision.RunningMode.VIDEO,

        num_faces=1,

        min_face_detection_confidence=(
            head_pose.MIN_FACE_DETECTION_CONFIDENCE
        ),

        min_face_presence_confidence=(
            head_pose.MIN_FACE_PRESENCE_CONFIDENCE
        ),

        min_tracking_confidence=(
            head_pose.MIN_TRACKING_CONFIDENCE
        )
    )

    previous_time = time.monotonic()

    previous_timestamp_ms = -1

    fps_history = deque(maxlen=20)

    camera_matrix = None
    distortion_coefficients = None

    try:

        with mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                success, frame = camera.read()

                if not success:

                    print("ERROR: Failed to read webcam frame.")
                    break

                # ----------------------------------
                # Mirror frame
                # ----------------------------------

                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                # Initialize camera parameters once
                if camera_matrix is None:

                    (
                        camera_matrix,
                        distortion_coefficients
                    ) = head_pose.create_camera_matrix(
                        width,
                        height
                    )

                # ----------------------------------
                # Convert frame to MediaPipe image
                # ----------------------------------

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = max(
                    int(time.monotonic() * 1000),
                    previous_timestamp_ms + 1
                )

                previous_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_count = len(result.face_landmarks)

                direction = "Unknown"
                pose = None

                # ----------------------------------
                # Face detected
                # ----------------------------------

                if face_count > 0:

                    face_landmarks = result.face_landmarks[0]

                    if DISPLAY_LANDMARKS:

                        head_pose.draw_landmarks(
                            frame,
                            face_landmarks
                        )

                    # Estimate head pose
                    pose = head_pose.estimate_head_pose(

                        face_landmarks,

                        width,
                        height,

                        camera_matrix,
                        distortion_coefficients
                    )

                    if pose is not None:

                        # ----------------------------------
                        # Calibration
                        # ----------------------------------

                        if not direction_classifier.is_calibrated:

                            direction_classifier.add_calibration_sample(
                                pose["yaw"],
                                pose["pitch"]
                            )

                        # ----------------------------------
                        # Classify direction
                        # ----------------------------------

                        classification = direction_classifier.classify(

                            yaw=pose["yaw"],

                            pitch=pose["pitch"],

                            face_detected=True
                        )

                        direction = classification["direction"]

                        # ----------------------------------
                        # Draw pose axes
                        # ----------------------------------

                        if DISPLAY_HEAD_AXES:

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
                        # Display angles
                        # ----------------------------------

                        draw_text(
                            frame,
                            f"Yaw: {pose['yaw']:.1f}",
                            (width - 220, 40)
                        )

                        draw_text(
                            frame,
                            f"Pitch: {pose['pitch']:.1f}",
                            (width - 220, 75)
                        )

                        draw_text(
                            frame,
                            f"Roll: {pose['roll']:.1f}",
                            (width - 220, 110)
                        )

                    else:

                        classification = direction_classifier.classify(
                            None,
                            None,
                            face_detected=False
                        )

                        direction = classification["direction"]

                else:

                    # No face means direction cannot be determined.
                    classification = direction_classifier.classify(
                        None,
                        None,
                        face_detected=False
                    )

                    direction = classification["direction"]

                # ----------------------------------
                # Temporal analysis
                # ----------------------------------

                current_timestamp = time.monotonic()

                metrics = temporal_analyzer.update(
                    direction,
                    timestamp=current_timestamp
                )

                # ----------------------------------
                # FPS calculation
                # ----------------------------------

                elapsed = max(
                    current_timestamp - previous_time,
                    1e-6
                )

                fps_history.append(1.0 / elapsed)

                fps = sum(fps_history) / len(fps_history)

                previous_time = current_timestamp

                # ----------------------------------
                # Dashboard
                # ----------------------------------

                draw_dashboard(
                    frame,
                    direction,
                    metrics,
                    direction_classifier,
                    fps,
                    face_count > 0 and pose is not None
                )

                # ----------------------------------
                # Event display and logging
                # ----------------------------------

                if metrics["events"]:

                    for event in metrics["events"]:

                        print(
                            "[EXAMVAR EVENT]",
                            event
                        )

                    display_events(
                        frame,
                        metrics["events"]
                    )

                # ----------------------------------
                # Face count
                # ----------------------------------

                draw_text(
                    frame,
                    f"Faces: {face_count}",
                    (width - 220, 150),
                    (255, 255, 0)
                )

                # ----------------------------------
                # Display webcam
                # ----------------------------------

                cv2.imshow(
                    "ExamVar - Temporal Behavior Analysis",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                # Quit
                if key == ord("q"):

                    break

                # Reset
                elif key == ord("r"):

                    direction_classifier.reset_calibration()

                    temporal_analyzer.reset()

                    print("Calibration and temporal metrics reset.")

    except KeyboardInterrupt:

        print("Webcam interrupted by user.")

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("=" * 55)
        print("TEMPORAL BEHAVIOR ANALYSIS STOPPED")
        print("=" * 55)


# ==================================================
# 7. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()
