
import cv2
import mediapipe as mp
import time
import importlib.util
from pathlib import Path

from direction_classifier import DirectionClassifier


# ==================================================
# 1. LOAD EXPERIMENT 2
# ==================================================

def load_head_pose_module():

    # Get the 03_Behavior_Detection directory
    behavior_root = Path(__file__).resolve().parents[1]

    # Exact path to Experiment 2
    module_path = (
        behavior_root
        / "2_head_pose"
        / "2_head_pose_webcam.py"
    )

    if not module_path.exists():

        raise FileNotFoundError(
            f"Experiment 2 file not found: {module_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "head_pose_module",
        module_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load module from: {module_path}"
        )

    head_pose = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(head_pose)

    print("Experiment 2 loaded successfully!")
    print(f"Module location: {module_path}")

    return head_pose



head_pose = load_head_pose_module()


# ==================================================
# 2. CONFIGURATION
# ==================================================

CAMERA_ID = head_pose.CAMERA_ID

CALIBRATION_SAMPLES = 60

WINDOW_NAME = "ExamVar - Head Direction Classification"


# ==================================================
# 3. DISPLAY HELPERS
# ==================================================

def draw_text(frame, text, position, color=(255, 255, 255), scale=0.65):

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


def draw_direction_info(frame, pose, classification, fps):

    height, width, _ = frame.shape

    direction = classification["direction"]

    relative_yaw = classification["relative_yaw"]
    relative_pitch = classification["relative_pitch"]

    calibrated = classification["calibrated"]

    # Face status
    draw_text(
        frame,
        "Face: Detected",
        (20, 30),
        (0, 255, 0)
    )

    # Raw head pose
    draw_text(
        frame,
        f"Yaw: {pose['yaw']:.1f} deg",
        (20, 70)
    )

    draw_text(
        frame,
        f"Pitch: {pose['pitch']:.1f} deg",
        (20, 105)
    )

    draw_text(
        frame,
        f"Roll: {pose['roll']:.1f} deg",
        (20, 140)
    )

    # Calibration information
    if not calibrated:

        draw_text(
            frame,
            f"Calibration: {direction}",
            (20, 190),
            (0, 255, 255)
        )

    else:

        draw_text(
            frame,
            f"Relative Yaw: {relative_yaw:.1f} deg",
            (20, 190)
        )

        draw_text(
            frame,
            f"Relative Pitch: {relative_pitch:.1f} deg",
            (20, 225)
        )

    # Direction classification
    direction_colors = {
        "Forward": (0, 255, 0),
        "Right": (255, 165, 0),
        "Left": (255, 165, 0),
        "Up": (255, 255, 0),
        "Down": (0, 165, 255),
        "Unknown": (0, 0, 255),
        "Calibrating": (0, 255, 255)
    }

    direction_color = direction_colors.get(
        direction,
        (255, 255, 255)
    )

    draw_text(
        frame,
        f"Direction: {direction}",
        (20, 275),
        direction_color,
        0.9
    )

    # FPS
    draw_text(
        frame,
        f"FPS: {fps:.1f}",
        (20, height - 20)
    )


def draw_calibration_screen(frame, classifier):

    progress = classifier.calibration_progress

    draw_text(
        frame,
        "CALIBRATION",
        (20, 190),
        (0, 255, 255),
        0.8
    )

    draw_text(
        frame,
        "Look straight at the camera",
        (20, 225),
        (255, 255, 255)
    )

    draw_text(
        frame,
        f"Samples: {progress}/{CALIBRATION_SAMPLES}",
        (20, 260),
        (0, 255, 255)
    )


# ==================================================
# 4. MAIN
# ==================================================

def main():

    behavior_root = Path(__file__).resolve().parents[1]

    model_path = (
        behavior_root
        / "1_face_landmarks"
        / "face_landmarker.task"
    )

    if not model_path.exists():

        print("Face Landmarker model not found.")
        print(model_path)
        return

    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():

        print("Could not open webcam.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Direction classifier
    classifier = DirectionClassifier(
        calibration_samples=CALIBRATION_SAMPLES,

        yaw_enter_threshold=20.0,
        pitch_enter_threshold=15.0,

        yaw_exit_threshold=15.0,
        pitch_exit_threshold=10.0,

        yaw_positive_direction="Right",
        pitch_positive_direction="Down"
    )

    print("ExamVar - Experiment 3: Head Direction Classification")
    print("Look straight at the camera during calibration.")
    print("Press C to recalibrate.")
    print("Press Q to quit.")

    previous_time = time.time()

    try:

        options = mp.tasks.vision.FaceLandmarkerOptions(

            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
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

        with mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                success, frame = camera.read()

                if not success:
                    print("Failed to read webcam frame.")
                    break

                # Keep the same mirrored camera convention as Experiment 2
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

                timestamp_ms = int(time.monotonic() * 1000)

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_count = len(result.face_landmarks)

                pose = None

                if face_count > 0:

                    face_landmarks = result.face_landmarks[0]

                    head_pose.draw_landmarks(
                        frame,
                        face_landmarks
                    )

                    camera_matrix, distortion_coefficients = (
                        head_pose.create_camera_matrix(width, height)
                    )

                    # Reuse Experiment 2 head-pose estimation
                    pose = head_pose.estimate_head_pose(
                        face_landmarks,
                        width,
                        height,
                        camera_matrix,
                        distortion_coefficients
                    )

                    if pose is not None:

                        # Collect calibration samples while not calibrated
                        if not classifier.is_calibrated:

                            classifier.add_calibration_sample(
                                pose["yaw"],
                                pose["pitch"]
                            )

                        # Classify the current head direction
                        classification = classifier.classify(
                            yaw=pose["yaw"],
                            pitch=pose["pitch"],
                            face_detected=True
                        )

                        # Draw 3D axes from Experiment 2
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

                        # Calibration or classification display
                        if not classifier.is_calibrated:

                            draw_calibration_screen(
                                frame,
                                classifier
                            )

                        else:

                            draw_direction_info(
                                frame,
                                pose,
                                classification,
                                0.0
                            )

                    else:

                        classifier.classify(
                            yaw=None,
                            pitch=None,
                            face_detected=False
                        )

                        draw_text(
                            frame,
                            "Head Pose Estimation Failed",
                            (20, 50),
                            (0, 0, 255)
                        )

                else:

                    classifier.classify(
                        yaw=None,
                        pitch=None,
                        face_detected=False
                    )

                    draw_text(
                        frame,
                        "Face: Not Detected",
                        (20, 50),
                        (0, 0, 255)
                    )

                    draw_text(
                        frame,
                        "Direction: Unknown",
                        (20, 90),
                        (0, 0, 255)
                    )

                # FPS calculation
                current_time = time.time()

                fps = 1.0 / max(
                    current_time - previous_time,
                    1e-6
                )

                previous_time = current_time

                draw_text(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, height - 20)
                )

                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):

                    classifier.reset_calibration()

                    print("Calibration reset.")
                    print("Look straight at the camera.")

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("Experiment 3 stopped.")


if __name__ == "__main__":
    main()