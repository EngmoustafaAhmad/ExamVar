
# ExamVar — Behavior Detection Module

## Overview

The Behavior Detection module is responsible for analyzing students' facial movements, head orientation, and upper-body behavior during examinations.

It uses computer vision techniques to extract facial and body landmarks, estimate head orientation, classify head direction, analyze movement patterns over time, and generate explainable behavioral events.

The module is designed as a sequence of six experiments. Each experiment builds on the outputs of the previous stages, creating a unified behavior-analysis pipeline.

The objective is not to automatically determine whether a student is cheating. Instead, the system identifies unusual or configurable behavioral patterns that may require attention from an invigilator.

## Module Objectives

- Detect and track students' facial landmarks in real time.
- Estimate head orientation using facial geometry.
- Classify head direction into meaningful categories.
- Analyze head movements and their duration over time.
- Identify configurable behavioral patterns.
- Detect hand and upper-body movements that may provide additional behavioral context.
- Generate timestamped behavioral events for human review.
- Provide explainable outputs that can eventually be integrated with ExamVar's student scoring and alert systems.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MediaPipe | Facial and body landmark detection |
| OpenCV | Camera capture, image processing, and visualization |
| NumPy | Numerical operations and coordinate calculations |
| SciPy | Optional mathematical and signal-processing operations |
| Matplotlib | Optional visualization and analysis of experimental results |

> The exact dependencies may vary depending on the experiment implementation.

## Project Structure

```text
03_Behavior_Detection/
│
├── face_landmarker.task
│
├── 01_Face_Landmarks/
│   ├── face_landmarks_webcam.py
│   ├── requirements.txt
│   └── README.md
│
├── 02_Head_Pose/
│   ├── head_pose_webcam.py
│   ├── requirements.txt
│   └── README.md
│
├── 03_Direction_Classification/
│   ├── direction_classifier.py
│   ├── requirements.txt
│   └── README.md
│
├── 04_Temporal_Analysis/
│   ├── temporal_analyzer.py
│   ├── requirements.txt
│   └── README.md
│
├── 05_Behavior_Events/
│   ├── behavior_event_detector.py
│   ├── requirements.txt
│   └── README.md
│
├── 06_Hand_And_Pose/
│   ├── hand_pose_webcam.py
│   ├── requirements.txt
│   └── README.md
│
├── 07_Integration/
│   ├── behavior_pipeline.py
│   ├── requirements.txt
│   └── README.md
│
├── requirements.txt
└── README.md
```

> This is the proposed organized structure. Existing scripts can remain in their current locations until the experiments are ready to be reorganized. The `07_Integration` directory is an integration stage, not a seventh experiment.

---

# Experiment 1 — Face Landmarks Detection

## Overview

This experiment implements real-time facial landmark detection using MediaPipe Face Landmarker and OpenCV.

The objective is to detect a student's face through a webcam, identify facial landmarks, and visualize them in real time.

Facial landmarks provide geometric information about facial features that will be used in subsequent experiments for head pose estimation and behavioral analysis.

## Objectives

- Detect a face in real-time webcam video.
- Extract facial landmarks.
- Visualize facial landmarks on the detected face.
- Monitor face detection status.
- Measure real-time processing performance using FPS.
- Establish the foundation for head pose estimation.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MediaPipe | Facial landmark detection |
| OpenCV | Webcam capture and visualization |
| NumPy | Numerical operations |

## Methodology

1. Capture frames from the webcam using OpenCV.
2. Convert frames from BGR to RGB format.
3. Pass the frames to MediaPipe Face Landmarker.
4. Detect facial landmarks.
5. Extract normalized landmark coordinates.
6. Convert normalized coordinates into image pixel coordinates.
7. Draw facial landmarks on the detected face.
8. Display detection status, face count, and FPS.

## Facial Landmarks

MediaPipe Face Landmarker provides facial landmark coordinates representing facial features and geometry.

Each landmark contains normalized coordinates:

- `x`: Horizontal position.
- `y`: Vertical position.
- `z`: Depth-related coordinate.

The normalized coordinates are converted into image pixel coordinates:

\[
X_{pixel}=x\times ImageWidth
\]

\[
Y_{pixel}=y\times ImageHeight
\]

## Detection Configuration

| Parameter | Value |
|---|---|
| Running Mode | Video |
| Maximum Faces | 1 |
| Minimum Face Detection Confidence | 0.5 |
| Minimum Face Presence Confidence | 0.5 |
| Minimum Tracking Confidence | 0.5 |
| Input | Webcam |
| Visualization | Facial landmarks |

## Expected Output

The application displays:

- Live webcam feed.
- Facial landmarks visualized as green points.
- Face detection status.
- Number of detected faces.
- Real-time FPS.

Example:

```text
Face Detected
Faces: 1
FPS: 30.0
```

When no face is detected:

```text
No Face Detected
Faces: 0
```

## Testing Scenarios

| Scenario | Purpose |
|---|---|
| Looking forward | Evaluate landmark stability |
| Turning head left | Evaluate horizontal tracking |
| Turning head right | Evaluate horizontal tracking |
| Looking up | Evaluate vertical tracking |
| Looking down | Evaluate vertical tracking |
| Moving closer | Evaluate scale variation |
| Moving farther away | Evaluate detection at different distances |
| Different lighting | Evaluate robustness |
| Partial facial occlusion | Evaluate detection limitations |

## Limitations

- Detects facial landmarks but does not estimate head orientation angles.
- Configured to detect one face only.
- Landmark accuracy may decrease under poor lighting or facial occlusion.
- Facial landmarks alone cannot determine eye gaze direction.
- Face detection does not provide behavioral or misconduct conclusions.

## Output for the Next Experiment

The output is a collection of facial landmark coordinates for each detected frame.

These coordinates are passed to Experiment 2 for head pose estimation.

**Status:** Completed

---

# Experiment 2 — Head Pose Estimation

## Overview

This experiment estimates the orientation of a student's head using facial landmarks extracted from Experiment 1.

It uses facial geometry and OpenCV's Perspective-n-Point (PnP) algorithm to estimate the rotation of the head relative to the camera.

The experiment calculates three orientation angles:

- **Yaw:** Horizontal head rotation.
- **Pitch:** Vertical head rotation.
- **Roll:** Head tilt.

These measurements provide numerical information about head orientation and serve as the foundation for direction classification.

## Objectives

- Extract selected facial landmarks.
- Identify important facial reference points.
- Estimate head rotation relative to the camera.
- Calculate yaw, pitch, and roll angles.
- Visualize head orientation using 3D axes.
- Display orientation values in real time.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MediaPipe | Facial landmark extraction |
| OpenCV | PnP pose estimation and visualization |
| NumPy | 3D geometry and matrix calculations |

## Selected Facial Landmarks

The experiment uses six reference landmarks:

| Landmark | MediaPipe Index | Purpose |
|---|---:|---|
| Nose tip | 1 | Central facial reference |
| Chin | 152 | Lower facial reference |
| Left eye outer corner | 263 | Eye reference |
| Right eye outer corner | 33 | Eye reference |
| Left mouth corner | 287 | Mouth reference |
| Right mouth corner | 57 | Mouth reference |

These points are matched with corresponding approximate 3D facial model coordinates.

## Methodology

1. Capture a webcam frame.
2. Detect facial landmarks using MediaPipe.
3. Extract the six selected facial reference points.
4. Convert normalized landmark coordinates into pixel coordinates.
5. Define a corresponding approximate 3D face model.
6. Construct the camera intrinsic matrix.
7. Apply OpenCV `solvePnP()` to estimate the head rotation and translation.
8. Convert the rotation vector into a rotation matrix using `cv2.Rodrigues()`.
9. Extract Euler angles representing yaw, pitch, and roll.
10. Visualize the estimated orientation using 3D coordinate axes.
11. Display orientation angles and FPS.

## Head Orientation Parameters

| Parameter | Description | Interpretation |
|---|---|---|
| Yaw | Rotation around the vertical axis | Left and right head movement |
| Pitch | Rotation around the horizontal axis | Up and down head movement |
| Roll | Rotation around the forward-facing axis | Head tilt |

The estimated angles are expressed in degrees.

## Core Algorithm

The main pose estimation function uses:

```python
success, rotation_vector, translation_vector = cv2.solvePnP(
    face_3d_model,
    facial_points_2d,
    camera_matrix,
    distortion_coefficients
)
```

The rotation vector is converted into a rotation matrix:

```python
rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
```

Euler angles can then be extracted:

```python
angles = cv2.RQDecomp3x3(rotation_matrix)[0]
```

> The exact sign and interpretation of the angles depend on the camera coordinate system, point ordering, and image mirroring. The implementation must be calibrated and tested before defining fixed direction thresholds.

## Camera Configuration

The initial implementation uses an approximate camera intrinsic matrix.

- Focal length is approximated using the image width.
- The optical center is approximated using the image center.
- Lens distortion is initially assumed to be zero.

Actual camera calibration can improve the accuracy of pose estimation.

## Expected Output

The application displays:

- Live webcam feed.
- Facial landmarks.
- 3D orientation axes.
- Yaw angle.
- Pitch angle.
- Roll angle.
- Real-time FPS.

Example:

```text
Head Pose
Yaw:  12.5°
Pitch: -4.2°
Roll:   1.8°
```

The values above are illustrative, not measured experimental results.

## Testing Scenarios

| Scenario | Expected Observation |
|---|---|
| Looking forward | Angles remain near calibrated neutral values |
| Turning left | Yaw changes |
| Turning right | Yaw changes in the opposite direction |
| Looking up | Pitch changes |
| Looking down | Pitch changes in the opposite direction |
| Tilting head | Roll changes |
| Moving closer | Pose estimation should remain usable within camera limits |
| Changing lighting | Evaluate landmark and pose stability |

## Limitations

- Uses an approximate 3D facial model.
- Uses approximate camera intrinsic parameters.
- Angle measurements may fluctuate due to landmark noise.
- Horizontal angle signs must be validated with the mirrored webcam feed.
- Head orientation does not necessarily represent eye gaze.
- Only the first detected face is analyzed in the current implementation.
- No temporal smoothing is applied unless explicitly added.

## Output for the Next Experiment

The output consists of:

```text
timestamp
yaw
pitch
roll
face_detected
```

These measurements are passed to Experiment 3 for head direction classification.

**Status:** Implementation and validation in progress.

---

# Experiment 3 — Head Direction Classification

## Overview

This experiment converts the numerical head orientation angles from Experiment 2 into meaningful direction categories.

Instead of displaying only yaw, pitch, and roll values, the system classifies the student's head orientation into understandable labels.

The classification is based on configurable angle thresholds and a calibrated neutral head position.

## Objectives

- Receive yaw, pitch, and roll measurements.
- Establish a neutral head orientation.
- Define configurable direction thresholds.
- Classify head orientation into direction categories.
- Display the classified direction in real time.
- Handle uncertain or invalid measurements.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Classification logic |
| NumPy | Numerical operations |
| OpenCV | Real-time visualization |
| MediaPipe | Source of facial landmarks |

## Input Data

The experiment receives the output of Experiment 2:

```python
{
    "yaw": 12.5,
    "pitch": -4.2,
    "roll": 1.8,
    "face_detected": True
}
```

The values are illustrative.

## Neutral Position Calibration

Before classifying directions, the system should establish the student's normal forward-facing position.

The neutral position can be calculated by collecting several valid measurements while the student looks forward.

For example:

\[
Yaw_{neutral}=\frac{1}{N}\sum_{i=1}^{N}Yaw_i
\]

\[
Pitch_{neutral}=\frac{1}{N}\sum_{i=1}^{N}Pitch_i
\]

The relative angles are:

\[
Yaw_{relative}=Yaw-Yaw_{neutral}
\]

\[
Pitch_{relative}=Pitch-Pitch_{neutral}
\]

This helps reduce errors caused by the initial position of the student's head or camera placement.

## Direction Categories

| Category | Description |
|---|---|
| Forward | Head approximately faces the camera |
| Left | Head rotates toward the left |
| Right | Head rotates toward the right |
| Up | Head rotates upward |
| Down | Head rotates downward |
| Unknown | Face is not detected or measurements are invalid |

## Classification Methodology

1. Receive yaw, pitch, and roll from Experiment 2.
2. Verify that the face is detected and measurements are valid.
3. Collect neutral measurements during calibration.
4. Calculate relative yaw and pitch.
5. Compare relative angles with configurable thresholds.
6. Assign the corresponding direction label.
7. Display the label and orientation values.
8. Return the classification with a timestamp.

Example rule logic:

```python
if not face_detected:
    direction = "Unknown"

elif yaw_relative > YAW_THRESHOLD:
    direction = "Right"

elif yaw_relative < -YAW_THRESHOLD:
    direction = "Left"

elif pitch_relative > PITCH_THRESHOLD:
    direction = "Down"

elif pitch_relative < -PITCH_THRESHOLD:
    direction = "Up"

else:
    direction = "Forward"
```

> The direction signs in this example are illustrative. They must be adjusted according to the actual coordinate convention and camera tests.

## Threshold Configuration

Thresholds should be configurable rather than permanently hardcoded.

| Parameter | Purpose |
|---|---|
| Yaw threshold | Determines horizontal head rotation |
| Pitch threshold | Determines vertical head rotation |
| Roll threshold | Optionally identifies head tilt |
| Neutral calibration duration | Determines calibration period |
| Stability threshold | Reduces rapid classification changes |

Threshold values should be selected through testing with the actual camera setup. No universal threshold is assumed.

## Expected Output

Example:

```text
Direction: Forward
Yaw: 2.1°
Pitch: -1.4°
Roll: 0.8°
```

When the student turns:

```text
Direction: Left
Yaw: -24.5°
Pitch: -2.0°
Roll: 1.1°
```

These are illustrative examples only.

## Testing Scenarios

| Scenario | Purpose |
|---|---|
| Normal forward position | Verify neutral classification |
| Turn left | Verify left classification |
| Turn right | Verify right classification |
| Look up | Verify up classification |
| Look down | Verify down classification |
| Slight head movement | Evaluate threshold stability |
| Head tilt | Evaluate optional roll handling |
| Face disappears | Verify Unknown classification |
| Repeated direction changes | Evaluate classification consistency |

## Limitations

- Head direction does not equal eye gaze direction.
- Thresholds may require calibration for different students and camera positions.
- Rapid head movement can cause unstable classifications.
- A direction label alone does not indicate suspicious behavior.
- Camera orientation and mirrored images can affect left/right interpretation.

## Output for the Next Experiment

The output is a timestamped sequence of direction classifications:

```python
{
    "timestamp": 1234567890,
    "direction": "Left",
    "yaw": -24.5,
    "pitch": -2.0,
    "roll": 1.1
}
```

This sequence is passed to Experiment 4 for temporal behavior analysis.

**Status:** Planned / implementation in progress.

---

# Experiment 4 — Temporal Behavior Analysis

## Overview

This experiment analyzes head direction over time rather than evaluating individual frames independently.

A student looking left in one frame does not necessarily represent an unusual behavior. However, repeatedly looking away, maintaining a particular direction for an extended period, or frequently changing head direction may represent patterns worth examining.

The temporal analysis stage uses timestamped direction classifications from Experiment 3 to calculate movement durations, frequencies, and patterns.

## Objectives

- Track head direction over time.
- Measure how long a student maintains a direction.
- Calculate the frequency of direction changes.
- Detect repeated looking-away patterns.
- Identify sustained head orientation.
- Maintain a time-based behavioral history.
- Provide structured measurements for the event detection stage.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Temporal analysis |
| NumPy | Statistical calculations |
| Collections / Deque | Time-window data storage |
| OpenCV | Optional live visualization |
| Pandas | Optional experimental analysis |

## Input Data

The experiment receives timestamped direction classifications:

```python
{
    "timestamp": 1234567890,
    "direction": "Left",
    "yaw": -24.5,
    "pitch": -2.0,
    "roll": 1.1
}
```

## Temporal Measurements

### 1. Direction Duration

Measures how long the student maintains a specific direction.

\[
Duration=t_{end}-t_{start}
\]

For example, if a student maintains a left-facing direction for several consecutive seconds, the system records the duration.

### 2. Direction Frequency

Counts how many times a particular direction occurs within a defined time window.

\[
Frequency=\frac{Number\ of\ occurrences}{Time\ window}
\]

### 3. Direction Change Count

Counts transitions between direction categories.

Example:

```text
Forward → Left → Forward → Right → Forward
```

The sequence contains four direction transitions.

### 4. Looking-Away Duration

Measures the accumulated time spent in non-forward directions.

\[
TotalLookingAway=\sum Duration_{non-forward}
\]

### 5. Repeated Looking-Away

Identifies repeated transitions from Forward to a non-forward direction and back.

The system can count these patterns within a configurable time window.

## Methodology

1. Receive timestamped direction classifications.
2. Store each classification in a time-based buffer.
3. Compare the current direction with the previous direction.
4. Detect direction transitions.
5. Calculate the duration of each direction.
6. Update direction frequency statistics.
7. Calculate accumulated looking-away duration.
8. Identify repeated direction changes.
9. Apply configurable temporal rules.
10. Return structured temporal measurements.

## Example Temporal History

| Timestamp | Direction | Duration |
|---|---|---:|
| 00:00:01 | Forward | 1 second |
| 00:00:02 | Forward | 1 second |
| 00:00:03 | Left | 1 second |
| 00:00:04 | Left | 1 second |
| 00:00:05 | Forward | 1 second |

Example summary:

```text
Current Direction: Forward
Left Duration: 2 seconds
Direction Changes: 2
Looking Away Duration: 2 seconds
```

These values are illustrative.

## Configurable Temporal Parameters

| Parameter | Purpose |
|---|---|
| Analysis window | Defines the period used for analysis |
| Sustained direction duration | Minimum duration for a sustained-direction pattern |
| Repeated movement count | Number of movements needed to trigger a pattern |
| Looking-away duration | Duration threshold for accumulated non-forward movement |
| Sampling interval | Controls how frequently measurements are processed |

These parameters must be validated experimentally and should not be treated as universal indicators of misconduct.

## Expected Output

```python
{
    "current_direction": "Forward",
    "direction_duration": 2.0,
    "looking_away_duration": 2.0,
    "direction_changes": 2,
    "left_occurrences": 1,
    "right_occurrences": 0,
    "analysis_window": 10.0
}
```

## Testing Scenarios

| Scenario | Purpose |
|---|---|
| Continuous forward position | Establish normal baseline |
| Short left movement | Verify duration calculation |
| Sustained left movement | Verify sustained-direction detection |
| Repeated left/right movement | Verify transition counting |
| Frequent direction changes | Evaluate movement frequency |
| Repeated looking away | Verify repeated-pattern detection |
| Missing face frames | Verify handling of missing observations |
| Irregular frame rate | Evaluate timestamp-based calculations |

## Limitations

- Classification errors can affect temporal measurements.
- Missing frames may interrupt duration calculations.
- Temporal patterns alone cannot establish intent.
- A student may naturally look around, read, write, or adjust posture.
- Thresholds require validation under real examination conditions.

## Output for the Next Experiment

The output consists of temporal behavior metrics:

```python
{
    "timestamp": 1234567890,
    "current_direction": "Forward",
    "looking_away_duration": 2.0,
    "direction_changes": 4,
    "repeated_looking_away": False
}
```

These measurements are passed to Experiment 5 for behavioral event generation.

**Status:** Planned / implementation in progress.

---

# Experiment 5 — Behavior Event Detection

## Overview

This experiment transforms temporal measurements into structured behavioral events.

Instead of treating every head movement as an event, it applies configurable rules to identify patterns that may require invigilator attention.

The event detection system is designed to be explainable. Every generated event should include its triggering rule, timestamp, measured values, and supporting evidence where available.

The system does not automatically accuse a student of misconduct. Events are indicators that must be reviewed by an authorized human.

## Objectives

- Receive temporal behavior measurements.
- Define configurable behavioral rules.
- Detect sustained head orientation patterns.
- Detect repeated looking-away patterns.
- Generate timestamped events.
- Store event severity and supporting evidence.
- Prevent excessive duplicate alerts.
- Provide explainable information for human review.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Rule engine and event generation |
| Datetime | Event timestamps |
| UUID | Unique event identifiers |
| JSON | Structured event representation |
| OpenCV | Optional evidence frame capture |
| NumPy | Numerical calculations |

## Input Data

The experiment receives temporal measurements from Experiment 4.

Example:

```python
{
    "current_direction": "Left",
    "looking_away_duration": 8.0,
    "direction_changes": 5,
    "repeated_looking_away": True
}
```

The values are illustrative.

## Behavioral Rules

Rules should be configurable and evaluated independently.

| Rule | Description | Example Trigger |
|---|---|---|
| Sustained Head Turn | Head remains in a non-forward direction for a configured duration | Left direction exceeds configured duration |
| Repeated Looking Away | Repeated transitions away from Forward | Movement count exceeds configured threshold |
| Frequent Direction Changes | Excessive direction changes within a time window | Changes exceed configured threshold |
| Extended Downward Orientation | Head remains downward for a configured duration | Down direction exceeds configured duration |
| Repeated Head Movement | Repeated head orientation changes | Pattern exceeds configured threshold |

These are candidate patterns, not evidence of cheating.

## Event Generation Methodology

1. Receive temporal behavior metrics.
2. Load active behavioral rules.
3. Evaluate each rule against the incoming measurements.
4. Determine whether a rule condition is satisfied.
5. Check whether a similar event is already active.
6. Apply duplicate prevention and cooldown logic.
7. Generate a unique event identifier.
8. Attach the triggering rule and measured values.
9. Attach an evidence reference when available.
10. Return the structured event for review.

## Event Structure

Each event should contain:

| Field | Description |
|---|---|
| event_id | Unique event identifier |
| student_id | Student associated with the event, when available |
| exam_session_id | Related examination session |
| room_id | Related examination room |
| event_type | Type of detected behavioral pattern |
| timestamp | Event creation time |
| duration | Duration of the detected pattern |
| severity | Configurable operational priority |
| rule_id | Rule responsible for the event |
| measurements | Supporting numerical values |
| evidence_reference | Reference to associated evidence, if available |
| review_status | Current human review status |

## Example Event

```json
{
    "event_id": "event-001",
    "event_type": "SUSTAINED_HEAD_TURN",
    "timestamp": "2026-12-06T09:30:00Z",
    "duration_seconds": 8.0,
    "severity": "MEDIUM",
    "rule_id": "RULE-001",
    "measurements": {
        "direction": "Left",
        "yaw": -28.5,
        "looking_away_duration": 8.0
    },
    "review_status": "PENDING_REVIEW"
}
```

The values and identifiers are illustrative.

## Duplicate Prevention

The system should avoid generating a new event for every frame while the same condition remains active.

Possible mechanisms include:

- Event activation state.
- Cooldown period.
- Event grouping.
- Minimum time between repeated events.
- Event resolution when the triggering condition ends.

For example, a sustained left-facing position should normally produce one event for the continuous occurrence, not hundreds of duplicate events.

## Event Lifecycle

```text
Behavior Pattern Detected
          |
          v
     Rule Evaluation
          |
          v
   Event Condition Met?
       /       \
     No         Yes
     |           |
 Continue     Duplicate Check
                 |
                 v
           Generate Event
                 |
                 v
           Attach Evidence
                 |
                 v
          Human Review
             /     \
         Reviewed  Escalated
```

## Expected Output

A collection of structured behavioral events that can be consumed by the ExamVar application.

## Testing Scenarios

| Scenario | Purpose |
|---|---|
| Normal forward movement | Ensure no unnecessary event |
| Short head turn | Verify duration threshold |
| Sustained head turn | Verify event generation |
| Repeated looking away | Verify repeated-pattern rule |
| Frequent direction changes | Verify frequency-based rule |
| Continuous triggering condition | Verify duplicate prevention |
| Condition resolved | Verify event lifecycle |
| Missing evidence | Verify event creation without evidence |

## Limitations

- Rule-based detection depends on configured thresholds.
- False positives may occur due to normal student behavior.
- Head movement does not prove communication or cheating.
- Evidence quality depends on camera placement and image quality.
- Events require human review before any administrative conclusion.

## ExamVar Integration

This experiment provides the bridge between computer vision analysis and the ExamVar monitoring platform.

Generated events can eventually be sent to:

- The smart screen associated with the examination room.
- The assigned invigilator's mobile application.
- The administrator dashboard.
- The student behavior scoring component.

The ExamVar application should preserve the event's original measurements and review history.

**Status:** Planned / implementation in progress.

---

# Experiment 6 — Hand and Upper-Body Pose Analysis

## Overview

This experiment extends behavior analysis beyond facial landmarks and head orientation.

It uses hand and body landmarks to analyze upper-body movement and selected hand-to-face interactions.

The purpose is to provide additional contextual information that may help distinguish ordinary movements from patterns requiring review.

For example, touching an ear, moving a hand near the face, or making repeated upper-body movements may be recorded as measurable observations.

These movements must not be interpreted as misconduct without additional context.

## Objectives

- Detect hand landmarks.
- Detect upper-body pose landmarks.
- Track hand positions relative to the face.
- Identify hand-to-face proximity.
- Detect selected upper-body movements.
- Measure movement duration and frequency.
- Provide additional features for behavior analysis.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MediaPipe Hand Landmarker | Hand landmark detection |
| MediaPipe Pose Landmarker | Body landmark detection |
| OpenCV | Webcam capture and visualization |
| NumPy | Coordinate calculations |

## Landmark Detection

### Hand Landmarks

MediaPipe Hand Landmarker provides hand landmarks such as:

- Wrist.
- Thumb joints.
- Index finger joints.
- Middle finger joints.
- Ring finger joints.
- Little finger joints.

These landmarks can be used to estimate hand position and movement.

### Upper-Body Pose Landmarks

MediaPipe Pose Landmarker provides body landmarks such as:

- Nose.
- Left and right shoulders.
- Left and right elbows.
- Left and right wrists.
- Left and right hips.

The experiment focuses on landmarks relevant to upper-body movement.

## Methodology

1. Capture webcam frames.
2. Convert frames into the required image format.
3. Run hand landmark detection.
4. Run pose landmark detection.
5. Extract hand and upper-body coordinates.
6. Convert normalized coordinates into pixel coordinates.
7. Calculate distances between selected hand and facial reference points.
8. Track the relative positions of hands and upper-body landmarks.
9. Identify configurable proximity and movement patterns.
10. Visualize landmarks and detected interactions.

## Hand-to-Face Proximity

The experiment can measure the distance between a hand landmark and a facial reference point.

For two 2D points:

\[
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

For example, the distance between the wrist and an ear-region facial landmark can be monitored.

Because pixel distance changes with camera distance and image resolution, normalized coordinates or scale-relative measurements should be considered.

## Candidate Movement Patterns

| Pattern | Description |
|---|---|
| Hand Near Face | Hand approaches a facial region |
| Hand Near Ear | Hand approaches the ear region |
| Hand Movement | Hand position changes over time |
| Upper-Body Movement | Shoulder or torso position changes |
| Repeated Hand-to-Face | Repeated proximity events |
| Unusual Movement Pattern | Configurable combination of movement measurements |

> These are geometric observations only. The system cannot reliably determine the purpose of a hand movement from proximity alone.

## Expected Output

Example:

```python
{
    "hand_detected": True,
    "pose_detected": True,
    "left_hand_near_face": False,
    "right_hand_near_face": True,
    "right_hand_near_ear": True,
    "upper_body_movement": True
}
```

The output is illustrative.

## Testing Scenarios

| Scenario | Purpose |
|---|---|
| Hands resting on desk | Establish normal hand position |
| Hand near face | Verify proximity detection |
| Hand near ear | Verify ear-region detection |
| Writing movement | Evaluate normal hand movement |
| Reading or holding paper | Evaluate hand-object interaction |
| Repeated hand movements | Evaluate movement frequency |
| Partial hand occlusion | Evaluate detection limitations |
| Multiple people in frame | Evaluate detection ambiguity |

## Limitations

- Hand landmarks may disappear when hands are occluded.
- Body pose accuracy depends on camera placement.
- A hand near the ear does not prove communication.
- Writing, reading, adjusting glasses, and ordinary movements may trigger proximity rules.
- The current experiment may analyze only the visible person or first detected person, depending on implementation.
- Reliable student-specific attribution requires person tracking and identity association.

## Output for Integration

The experiment provides hand and pose measurements that can be combined with facial and temporal measurements.

Example:

```python
{
    "timestamp": 1234567890,
    "hand_detected": True,
    "pose_detected": True,
    "hand_face_distance": 0.12,
    "hand_near_ear": True,
    "upper_body_movement": True
}
```

The measurements are illustrative.

**Status:** Planned / implementation in progress.

---

# Integration — Complete Behavior Analysis Pipeline

## Overview

After completing the six experiments, their outputs can be connected into a unified pipeline.

The integration stage is responsible for coordinating the experiments, combining their outputs, and providing a consistent data structure for ExamVar.

It is an integration stage rather than an additional experiment.

## Complete Pipeline

```text
             Webcam Input
                  |
                  v
       Experiment 1: Face Landmarks
                  |
                  v
       Experiment 2: Head Pose
                  |
                  v
    Experiment 3: Direction Classification
                  |
                  v
      Experiment 4: Temporal Analysis
                  |
                  v
      Experiment 5: Behavior Events
                  ^
                  |
       Experiment 6: Hand & Pose
                  |
                  v
          Feature Integration
                  |
                  v
        Structured Event Output
                  |
                  v
           ExamVar Platform
                  |
        +---------+----------+
        |         |          |
        v         v          v
    Smart      Invigilator  Admin
    Screen        App     Dashboard
```

Experiment 6 operates alongside the facial analysis pipeline. Its measurements can be combined with temporal and event analysis rather than being treated as a mandatory sequential step after Experiment 5.

## Unified Processing Flow

1. Capture video frames from the camera.
2. Detect facial landmarks.
3. Estimate head orientation.
4. Classify head direction.
5. Track direction changes over time.
6. Detect hand and upper-body landmarks.
7. Calculate movement and proximity features.
8. Evaluate configured behavioral rules.
9. Generate explainable events.
10. Associate events with an examination session and room.
11. Send events to the ExamVar platform for human review.

## Unified Output Structure

A future integration layer may expose a structured record such as:

```json
{
    "timestamp": "2026-12-06T09:30:00Z",
    "face": {
        "detected": true,
        "landmark_count": 478
    },
    "head_pose": {
        "yaw": -24.5,
        "pitch": -2.0,
        "roll": 1.1
    },
    "direction": {
        "label": "Left"
    },
    "temporal_analysis": {
        "looking_away_duration": 8.0,
        "direction_changes": 5
    },
    "hand_pose": {
        "hand_detected": true,
        "pose_detected": true,
        "hand_near_face": false
    },
    "events": [
        {
            "event_type": "SUSTAINED_HEAD_TURN",
            "severity": "MEDIUM",
            "review_status": "PENDING_REVIEW"
        }
    ]
}
```

This is a proposed integration schema, not a statement that all fields are currently implemented.

## Integration Considerations

- Every measurement should have a timestamp.
- Missing detections should be represented explicitly.
- Events should be associated with the correct room and examination session.
- Measurements should be preserved for explainability.
- Event generation should include duplicate prevention.
- The system should distinguish between observations, generated events, and human decisions.
- Human review must remain part of the decision process.
- Student identity association must be validated before attributing events to an individual.

---

# Testing and Evaluation Strategy

Each experiment should be evaluated independently before full integration.

| Experiment | Main Evaluation Criteria |
|---|---|
| Face Landmarks | Landmark visibility, stability, FPS |
| Head Pose | Angle stability, direction response, pose accuracy |
| Direction Classification | Classification consistency, calibration behavior |
| Temporal Analysis | Duration accuracy, frequency accuracy, missing-frame handling |
| Behavior Events | Rule correctness, duplicate prevention, event traceability |
| Hand and Pose | Landmark visibility, proximity measurement, movement consistency |
| Integration | Data consistency, latency, failure handling |

## Important Evaluation Metrics

### Processing Performance

- FPS.
- Average processing time per frame.
- End-to-end pipeline latency.

### Detection Reliability

- Face detection success rate.
- Landmark tracking stability.
- Hand and pose detection availability.

### Classification Reliability

- Direction classification accuracy against manually labeled test observations.
- Confusion matrix.
- Precision and recall for explicitly defined test cases.

### Event Reliability

- Correct rule activation.
- False-positive event rate.
- Duplicate event rate.
- Event generation latency.

> Performance and accuracy values should be added only after running documented tests. Do not report assumed values as measured results.

---

# Known Technical Limitations

The Behavior Detection module has several general limitations:

1. Camera placement influences landmark and pose estimation.
2. Poor lighting and occlusion can reduce detection reliability.
3. Head direction is not equivalent to eye gaze.
4. Normal student actions can resemble configured behavioral patterns.
5. Different students may have different natural movement patterns.
6. A single camera may not provide enough information for reliable person attribution in a crowded room.
7. Frame drops can affect temporal measurements.
8. Behavioral events require contextual interpretation and human review.

---

# Future Improvements

Potential improvements include:

- Camera intrinsic calibration.
- Neutral head-pose calibration for each student.
- Temporal smoothing of yaw, pitch, and roll.
- Person detection and multi-student tracking.
- Student-to-camera-region association.
- Eye gaze estimation.
- Better hand-to-face interaction analysis.
- Adaptive behavioral thresholds.
- Configurable rule management.
- Evidence frame and video clip extraction.
- Integration with the student scoring system.
- Real-time event delivery to the smart screen and invigilator application.
- Performance optimization for continuous multi-camera processing.

---

# ExamVar System Integration

The Behavior Detection module is one component of the ExamVar AI system.

Its outputs can contribute to the larger monitoring workflow:

```text
Camera
  |
  v
Object Detection
  |
  v
Behavior Detection
  |
  v
Student-Level Measurements
  |
  v
Behavior Scoring
  |
  v
Alert Generation
  |
  v
Smart Screen
  |
  v
Invigilator Mobile App
  |
  v
Admin Dashboard
```

The behavior module should provide measurements and explainable events. The student scoring component may combine multiple independent signals according to documented rules.

A score or event is not a final misconduct decision.

## Human Review and Alert Workflow

1. A configured behavioral pattern is detected.
2. The system creates an event with supporting measurements.
3. The event is associated with the relevant examination room and session.
4. The smart screen sends an alert to the assigned invigilator.
5. The invigilator reviews the alert and records a response.
6. If no response is received within the configured five-minute period, the system escalates the alert to the administrator dashboard.
7. The administrator reviews the incident and its available evidence.

The five-minute escalation is an ExamVar application-level workflow. It should be implemented and enforced by the backend, not by the computer vision module itself.

---

# Experiment Status

| Stage | Experiment | Status |
|---|---|---|
| 01 | Face Landmarks Detection | Completed |
| 02 | Head Pose Estimation | Implementation and validation in progress |
| 03 | Head Direction Classification | Planned |
| 04 | Temporal Behavior Analysis | Planned |
| 05 | Behavior Event Detection | Planned |
| 06 | Hand and Upper-Body Pose Analysis | Planned |
| — | Pipeline Integration | Planned |

Update these statuses as each experiment is implemented and tested.

---

## Project Information

**Project:** ExamVar — AI-Assisted Exam Monitoring System  
**Module:** Behavior Detection  
**Experiments:** 6  
**Programming Language:** Python  
**Primary Frameworks:** MediaPipe and OpenCV  
**Purpose:** Real-time computer vision-based behavior analysis for examination monitoring

**Important:** This module provides computer vision observations and behavioral indicators for human review. It does not independently determine whether a student has committed academic misconduct.
