# Experiment 1 — Face Landmarks Detection

## Overview

This experiment implements real-time facial landmark detection using **MediaPipe Face Landmarker** and **OpenCV**.

The objective is to detect a student's face through a webcam, identify facial landmarks, and visualize them in real time. This experiment serves as the foundation for the Behavior Analysis module in ExamVar.

Facial landmarks provide geometric information about facial features that can later be used for head pose estimation, direction classification, and behavioral analysis.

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

## Project Structure

```text
01_Face_Landmarks/
│
├── face_landmarks_webcam.py
├── face_landmarker.task
├── requirements.txt
└── README.md
```

## Methodology

The experiment follows these steps:

1. Capture frames from the webcam using OpenCV.
2. Convert frames from BGR to RGB format.
3. Pass the frames to MediaPipe Face Landmarker.
4. Detect facial landmarks.
5. Extract normalized landmark coordinates.
6. Convert landmark coordinates into image pixel coordinates.
7. Draw the landmarks on the detected face.
8. Display detection status, face count, and FPS.

## Facial Landmarks

MediaPipe Face Landmarker provides facial landmark coordinates representing important facial features and facial geometry.

Each landmark contains normalized coordinates:

- `x`: Horizontal position.
- `y`: Vertical position.
- `z`: Depth-related coordinate.

The normalized coordinates are converted into image pixel coordinates for visualization.

\[
X_{pixel}=x\times ImageWidth
\]

\[
Y_{pixel}=y\times ImageHeight
\]

## Detection Configuration

The current experiment uses the following configuration:

| Parameter | Value |
|---|---|
| Running Mode | Video |
| Maximum Faces | 1 |
| Minimum Face Detection Confidence | 0.5 |
| Minimum Face Presence Confidence | 0.5 |
| Minimum Tracking Confidence | 0.5 |
| Input | Webcam |
| Visualization | Facial landmarks |

The maximum number of faces is set to one because this experiment focuses on analyzing an individual student's facial movements.

## Expected Output

The application displays a live webcam feed with:

- Facial landmarks visualized as green points.
- Face detection status.
- Number of detected faces.
- Real-time FPS.

Example status:

```text
Face Detected
Faces: 1
FPS: 30.0
```

When the face is not visible, the application displays:

```text
No Face Detected
Faces: 0
```

## Testing Scenarios

The experiment is tested under different conditions:

| Scenario | Purpose |
|---|---|
| Looking forward | Evaluate landmark stability |
| Turning head left | Evaluate tracking during horizontal movement |
| Turning head right | Evaluate tracking during horizontal movement |
| Looking up | Evaluate tracking during vertical movement |
| Looking down | Evaluate tracking during vertical movement |
| Moving closer to camera | Evaluate scale variation |
| Moving farther from camera | Evaluate detection at different distances |
| Different lighting conditions | Evaluate robustness |
| Partial facial occlusion | Evaluate detection limitations |

## Limitations

- Detects and tracks facial landmarks but does not estimate head orientation angles.
- Configured to detect one face only.
- Landmark accuracy may decrease under poor lighting or significant facial occlusion.
- Facial landmarks alone cannot determine eye gaze direction.
- Face detection does not provide behavioral or misconduct conclusions.

## Future Work

The facial landmarks extracted in this experiment will be used in the next stage:

**Experiment 2 — Head Pose Estimation**

The next experiment will calculate:

- Yaw: Horizontal head rotation.
- Pitch: Vertical head rotation.
- Roll: Head tilt.

These measurements will be used to develop direction classification and temporal behavior analysis.

## ExamVar Integration

This experiment represents the first component of the Behavior Analysis module.

The detected facial landmarks will eventually contribute to a pipeline combining facial analysis, head pose estimation, temporal behavior analysis, event generation, and human review.

---

**Project:** ExamVar — AI-Assisted Exam Monitoring System  
**Module:** Behavior Detection  
**Experiment:** 01 — Face Landmarks Detection  
**Status:** Completed
