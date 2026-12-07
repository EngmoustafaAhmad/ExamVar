
from direction_classifier import DirectionClassifier

classifier = DirectionClassifier(
    calibration_samples=5,
    yaw_enter_threshold=20,
    pitch_enter_threshold=15,
    yaw_exit_threshold=15,
    pitch_exit_threshold=10,
    yaw_positive_direction="Right",
    pitch_positive_direction="Down",
)

# Simulate five forward-facing calibration measurements.
for _ in range(5):
    classifier.add_calibration_sample(yaw=0, pitch=0)

print("Calibrated:", classifier.is_calibrated)
print("Neutral yaw:", classifier.neutral_yaw)
print("Neutral pitch:", classifier.neutral_pitch)

# Simulate head movements.
test_cases = [
    ("Forward", 5, 2),
    ("Right", 25, 2),
    ("Left", -25, 2),
    ("Down", 2, 20),
    ("Up", 2, -20),
    ("Forward", 2, 2),
]

for expected, yaw, pitch in test_cases:
    result = classifier.classify(yaw, pitch)

    print(
        f"Expected: {expected:8} | "
        f"Actual: {result['direction']:8} | "
        f"Yaw: {result['relative_yaw']} | "
        f"Pitch: {result['relative_pitch']}"
    )
