# Study Monitor 👀📚

A webcam program that watches you study and yells **"BRO STUDY WHAT ARE U DOING???"** when you get distracted.

## What it detects
- **Sleeping**: eyes closed for too long (eye aspect ratio with MediaPipe Face Mesh)
- **Looking away**: head turned sideways for a few seconds
- **Not at desk**: no face visible
- **Phone in hand**: YOLOv8 object detection

It calibrates to *your* normal face position for the first few seconds (press **C** to recalibrate), so it works for different people and camera angles.

## Tech
Python · OpenCV · MediaPipe · Ultralytics YOLOv8 · Pygame (voice alerts)

## Run
```
pip install opencv-python mediapipe ultralytics pygame numpy
python studymonitor.py
```
The YOLO model (`yolov8s.pt`) downloads automatically the first time.
Voice alert clips are the `.wav` files. Regenerate them with `make_voices.py`.

## Tuning
Every threshold (sleep time, look-away sensitivity, phone confidence) is at the top of `studymonitor.py`.

---
Made by Saad Anayat, Computer Engineering, COMSATS University Islamabad.
