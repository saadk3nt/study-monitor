import os
import time
from collections import deque

import cv2
import numpy as np
import pygame
import mediapipe as mp
from ultralytics import YOLO

# =====================  SETTINGS (tune these)  =====================
MESSAGE = "BRO STUDY WHAT ARE U DOING???"

CALIBRATION_SECONDS = 4      # at start, look at your screen normally
                             # (press C anytime to recalibrate)

# Sleeping: eyes closed compared to YOUR normal open-eye size
EAR_RATIO = 0.65             # lower = harder to trigger
SLEEP_SECONDS = 2.5

# Looking away: head turned sideways compared to YOUR normal position
YAW_DEVIATION = 0.30         # higher = less sensitive
LOOK_AWAY_SECONDS = 4.0      # must stay turned this long
NO_FACE_SECONDS = 4.0        # face not visible this long = not at desk

# Phone detection
PHONE_MODEL = "yolov8s.pt"   # bigger than yolov8n, much better with phones
PHONE_CONFIDENCE = 0.25      # lower = detects more (but more false alarms)
PHONE_CHECK_EVERY = 3        # run detection every N frames
PHONE_HITS_NEEDED = 3        # phone must be seen in this many of the last 8 checks
PHONE_SECONDS = 1.0          # phone must stay visible this long

# Sounds (WAV files in the same folder). Change the mapping here to swap them.
SOUND_FILES = {
    "Using phone": "rkh_teri.wav",
    "Sleeping": "deyari_laga.wav",
    "Looking away": "chuti_kr.wav",
    "Not at desk": "chuti_kr.wav",
}
# ====================================================================

# ---------- Sounds ----------
pygame.mixer.init()
BASE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def load_sound(name):
    if name not in _cache:
        _cache[name] = pygame.mixer.Sound(os.path.join(BASE, name))
    return _cache[name]


SOUNDS = {reason: load_sound(f) for reason, f in SOUND_FILES.items()}

# ---------- Models ----------
face_mesh = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)
yolo = YOLO(PHONE_MODEL)     # downloads automatically the first time
PHONE_CLASS_ID = 67          # "cell phone" in COCO

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def eye_aspect_ratio(pts, idx):
    p = [pts[i] for i in idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return (v1 + v2) / (2.0 * h)


def head_pose(pts):
    """Rough yaw/pitch from landmark positions."""
    nose, forehead, chin = pts[1], pts[10], pts[152]
    left, right = pts[234], pts[454]
    yaw = (nose[0] - (left[0] + right[0]) / 2) / (right[0] - left[0])
    pitch = (nose[1] - forehead[1]) / (chin[1] - forehead[1])
    return yaw, pitch


def since(start):
    return time.time() - start if start else 0


def new_calibration():
    return {"start": time.time(), "ear": [], "yaw": [], "pitch": []}


# ---------- State ----------
cap = cv2.VideoCapture(0)
ear_hist = deque(maxlen=5)
yaw_hist = deque(maxlen=5)

t_eyes = t_away = t_noface = t_phone = None
phone_hist = deque(maxlen=8)
phone_boxes = []
frame_count = 0

baseline = None              # (ear, yaw, pitch) after calibration
calib = new_calibration()
last_reason = None

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    now = time.time()
    reason = None

    # ----- Phone detection -----
    frame_count += 1
    if frame_count % PHONE_CHECK_EVERY == 0:
        res = yolo(frame, verbose=False, conf=PHONE_CONFIDENCE,
                   classes=[PHONE_CLASS_ID])[0]
        phone_boxes = []
        for box, conf in zip(res.boxes.xyxy.cpu().numpy().astype(int),
                             res.boxes.conf.cpu().numpy()):
            phone_boxes.append((box, float(conf)))
        phone_hist.append(len(phone_boxes) > 0)
    for box, conf in phone_boxes:
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
        cv2.putText(frame, f"phone {conf:.2f}", (box[0], max(box[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    phone_active = sum(phone_hist) >= PHONE_HITS_NEEDED

    # ----- Face analysis -----
    result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    face_found = bool(result.multi_face_landmarks)
    ear_s = yaw_s = None

    if face_found:
        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm])
        ear = (eye_aspect_ratio(pts, LEFT_EYE) + eye_aspect_ratio(pts, RIGHT_EYE)) / 2
        yaw, pitch = head_pose(pts)
        ear_hist.append(ear)
        yaw_hist.append(yaw)
        ear_s = float(np.mean(ear_hist))     # smoothed values
        yaw_s = float(np.mean(yaw_hist))

        if calib is not None:
            calib["ear"].append(ear)
            calib["yaw"].append(yaw)
            calib["pitch"].append(pitch)

    # ----- Calibration -----
    if calib is not None:
        left = CALIBRATION_SECONDS - since(calib["start"])
        if left <= 0:
            if len(calib["ear"]) >= 15:
                baseline = (float(np.median(calib["ear"])),
                            float(np.median(calib["yaw"])),
                            float(np.median(calib["pitch"])))
                calib = None
                t_eyes = t_away = t_noface = t_phone = None
            else:
                calib = new_calibration()    # face wasn't visible, try again
        if calib is not None:
            cv2.putText(frame, f"Calibrating... look at your screen ({max(left, 0):.0f}s)",
                        (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # ----- Decide what the student is doing -----
    if baseline is not None:
        base_ear, base_yaw, _ = baseline

        # phone timer
        t_phone = (t_phone or now) if phone_active else None

        if face_found:
            t_noface = None
            eyes_closed = ear_s < base_ear * EAR_RATIO
            turned = abs(yaw_s - base_yaw) > YAW_DEVIATION
            t_eyes = (t_eyes or now) if eyes_closed else None
            t_away = (t_away or now) if turned else None

            cv2.putText(frame,
                        f"eyes:{ear_s / base_ear:.2f} (<{EAR_RATIO}=closed)  turn:{abs(yaw_s - base_yaw):.2f} (>{YAW_DEVIATION}=away)",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            t_eyes = t_away = None
            t_noface = t_noface or now

        if since(t_phone) > PHONE_SECONDS:
            reason = "Using phone"
        elif since(t_eyes) > SLEEP_SECONDS:
            reason = "Sleeping"
        elif since(t_away) > LOOK_AWAY_SECONDS:
            reason = "Looking away"
        elif since(t_noface) > NO_FACE_SECONDS:
            reason = "Not at desk"

    # ----- Sound: switch cleanly when the reason changes -----
    if reason != last_reason:
        pygame.mixer.stop()
        last_reason = reason
    if reason:
        snd = SOUNDS.get(reason)
        if snd and not pygame.mixer.get_busy():
            snd.play()

    # ----- Output -----
    if reason:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 12)
        cv2.putText(frame, MESSAGE, (20, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        cv2.putText(frame, f"({reason})", (20, h // 2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    elif baseline is not None:
        cv2.putText(frame, "Studying... good", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)

    cv2.imshow("Study Monitor (Q = quit, C = recalibrate)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        baseline = None
        calib = new_calibration()
        ear_hist.clear()
        yaw_hist.clear()
        t_eyes = t_away = t_noface = t_phone = None

cap.release()
cv2.destroyAllWindows()
