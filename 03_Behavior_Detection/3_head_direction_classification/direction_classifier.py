
from collections import deque
from statistics import median


class DirectionClassifier:
    """
    Classifies head orientation using relative yaw and pitch angles.

    Calibration:
        Collects neutral yaw and pitch measurements.

    Classification:
        Forward, Left, Right, Up, Down, Unknown.

    Stability:
        Uses separate entry and exit thresholds to reduce
        rapid switching around classification boundaries.
    """

    def __init__(
        self,
        calibration_samples=60,
        yaw_enter_threshold=20.0,
        pitch_enter_threshold=15.0,
        yaw_exit_threshold=15.0,
        pitch_exit_threshold=10.0,
        yaw_positive_direction="Right",
        pitch_positive_direction="Down",
    ):
        if calibration_samples < 1:
            raise ValueError("calibration_samples must be at least 1")

        if yaw_exit_threshold >= yaw_enter_threshold:
            raise ValueError("Yaw exit threshold must be lower than entry threshold")

        if pitch_exit_threshold >= pitch_enter_threshold:
            raise ValueError("Pitch exit threshold must be lower than entry threshold")

        if yaw_positive_direction not in ("Left", "Right"):
            raise ValueError("yaw_positive_direction must be Left or Right")

        if pitch_positive_direction not in ("Up", "Down"):
            raise ValueError("pitch_positive_direction must be Up or Down")

        self.calibration_samples = calibration_samples

        self.yaw_enter_threshold = yaw_enter_threshold
        self.pitch_enter_threshold = pitch_enter_threshold

        self.yaw_exit_threshold = yaw_exit_threshold
        self.pitch_exit_threshold = pitch_exit_threshold

        self.yaw_positive_direction = yaw_positive_direction
        self.pitch_positive_direction = pitch_positive_direction

        self._yaw_samples = []
        self._pitch_samples = []

        self.neutral_yaw = None
        self.neutral_pitch = None

        self.current_direction = "Unknown"

    @property
    def is_calibrated(self):
        return (
            self.neutral_yaw is not None
            and self.neutral_pitch is not None
        )

    @property
    def calibration_progress(self):
        return min(
            len(self._yaw_samples) / self.calibration_samples,
            1.0
        )

    def add_calibration_sample(self, yaw, pitch):
        """
        Adds one valid forward-facing sample.

        Call this only while the student is looking forward.
        """
        if self.is_calibrated:
            return True

        if not self._valid_angle(yaw) or not self._valid_angle(pitch):
            return False

        self._yaw_samples.append(float(yaw))
        self._pitch_samples.append(float(pitch))

        if len(self._yaw_samples) >= self.calibration_samples:
            self.neutral_yaw = median(self._yaw_samples)
            self.neutral_pitch = median(self._pitch_samples)

            self.current_direction = "Forward"
            return True

        return False

    def reset_calibration(self):
        """Resets calibration and direction state."""
        self._yaw_samples.clear()
        self._pitch_samples.clear()

        self.neutral_yaw = None
        self.neutral_pitch = None

        self.current_direction = "Unknown"

    @staticmethod
    def _valid_angle(value):
        try:
            return value is not None and abs(float(value)) != float("inf") and float(value) == float(value)
        except (TypeError, ValueError):
            return False

    def _get_candidate_direction(self, relative_yaw, relative_pitch):
        """
        Determines the strongest direction using normalized thresholds.
        """

        yaw_strength = abs(relative_yaw) / self.yaw_enter_threshold
        pitch_strength = abs(relative_pitch) / self.pitch_enter_threshold

        candidates = []

        if yaw_strength >= 1.0:
            direction = (
                self.yaw_positive_direction
                if relative_yaw > 0
                else ("Left" if self.yaw_positive_direction == "Right" else "Right")
            )
            candidates.append((yaw_strength, direction))

        if pitch_strength >= 1.0:
            direction = (
                self.pitch_positive_direction
                if relative_pitch > 0
                else ("Up" if self.pitch_positive_direction == "Down" else "Down")
            )
            candidates.append((pitch_strength, direction))

        if not candidates:
            return "Forward"

        return max(candidates, key=lambda item: item[0])[1]


    def _should_keep_current_direction(self, relative_yaw, relative_pitch):
        """Keep the current direction only if its axis and sign remain valid."""

        if self.current_direction == "Right":
            return (
                relative_yaw >= self.yaw_exit_threshold
                if self.yaw_positive_direction == "Right"
                else relative_yaw <= -self.yaw_exit_threshold
            )

        if self.current_direction == "Left":
            return (
                relative_yaw >= self.yaw_exit_threshold
                if self.yaw_positive_direction == "Left"
                else relative_yaw <= -self.yaw_exit_threshold
            )

        if self.current_direction == "Down":
            return (
                relative_pitch >= self.pitch_exit_threshold
                if self.pitch_positive_direction == "Down"
                else relative_pitch <= -self.pitch_exit_threshold
            )

        if self.current_direction == "Up":
            return (
                relative_pitch >= self.pitch_exit_threshold
                if self.pitch_positive_direction == "Up"
                else relative_pitch <= -self.pitch_exit_threshold
            )

        return False


    def classify(self, yaw, pitch, face_detected=True):
        """
        Classifies the current head direction.

        Returns a dictionary containing the direction and relative angles.
        """

        if not face_detected:
            self.current_direction = "Unknown"

            return {
                "direction": "Unknown",
                "relative_yaw": None,
                "relative_pitch": None,
                "calibrated": self.is_calibrated,
            }

        if not self._valid_angle(yaw) or not self._valid_angle(pitch):
            self.current_direction = "Unknown"

            return {
                "direction": "Unknown",
                "relative_yaw": None,
                "relative_pitch": None,
                "calibrated": self.is_calibrated,
            }

        if not self.is_calibrated:
            return {
                "direction": "Calibrating",
                "relative_yaw": None,
                "relative_pitch": None,
                "calibrated": False,
            }

        relative_yaw = float(yaw) - self.neutral_yaw
        relative_pitch = float(pitch) - self.neutral_pitch

        if self._should_keep_current_direction(
            relative_yaw,
            relative_pitch
        ):
            direction = self.current_direction
        else:
            direction = self._get_candidate_direction(
                relative_yaw,
                relative_pitch
            )

        self.current_direction = direction

        return {
            "direction": direction,
            "relative_yaw": round(relative_yaw, 2),
            "relative_pitch": round(relative_pitch, 2),
            "calibrated": True,
        }
