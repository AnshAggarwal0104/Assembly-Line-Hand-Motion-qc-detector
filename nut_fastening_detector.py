import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import time
import urllib.request
import os

# Auto-download model if not present
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)

# Initialize MediaPipe Tasks HandLandmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)

# Hand skeleton connections for drawing
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),         # Thumb
    (0,5),(5,6),(6,7),(7,8),         # Index
    (5,9),(9,10),(10,11),(11,12),    # Middle
    (9,13),(13,14),(14,15),(15,16),  # Ring
    (13,17),(17,18),(18,19),(19,20), # Pinky
    (0,17)                           # Palm base
]

# Define Bolt/Nut Region of Interest (x1, y1, x2, y2)
NUT_ROI = (220, 140, 420, 340)

# Thresholds
TARGET_ANTICLOCKWISE_DEG = 180.0
CLOCKWISE_FAULT_DEG = -90.0
CYCLE_TIMEOUT_SEC = 20.0

# State variables
prev_angle = None
cumulative_angle = 0.0
status = "WAITING FOR WORKER"
status_color = (255, 255, 0)
cycle_start_time = None
hand_entered_roi = False

def get_hand_angle(landmarks, width, height):
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    x1, y1 = wrist.x * width, wrist.y * height
    x2, y2 = middle_mcp.x * width, middle_mcp.y * height
    angle_rad = math.atan2(y1 - y2, x2 - x1)
    return math.degrees(angle_rad), (int(x2), int(y2))

def is_inside_roi(point, roi):
    px, py = point
    x1, y1, x2, y2 = roi
    return x1 <= px <= x2 and y1 <= py <= y2

def draw_landmarks(frame, landmarks, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pts[start], pts[end], (0, 255, 0), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)

cap = cv2.VideoCapture(0)
start_ms = int(time.time() * 1000)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Convert to MediaPipe Image object
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int(time.time() * 1000) - start_ms
    results = detector.detect_for_video(mp_image, timestamp_ms)

    if cycle_start_time is None:
        cycle_start_time = time.time()

    elapsed = time.time() - cycle_start_time

    if elapsed > CYCLE_TIMEOUT_SEC and status not in ["RIGHT (PROPERLY FASTENED)", "DEFAULTER: CLOCKWISE MOTION"]:
        status = "DEFAULTER: MISSED NUT / TIMEOUT"
        status_color = (0, 0, 255)

    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            draw_landmarks(frame, hand_landmarks, w, h)
            curr_angle, palm_center = get_hand_angle(hand_landmarks, w, h)
            cv2.circle(frame, palm_center, 8, (255, 0, 255), -1)

            if is_inside_roi(palm_center, NUT_ROI):
                hand_entered_roi = True
                if prev_angle is not None:
                    delta = curr_angle - prev_angle
                    if delta > 180:
                        delta -= 360
                    elif delta < -180:
                        delta += 360
                    if abs(delta) > 1.5:
                        cumulative_angle += delta

                prev_angle = curr_angle

                if status not in ["RIGHT (PROPERLY FASTENED)", "DEFAULTER: CLOCKWISE MOTION"]:
                    if cumulative_angle >= TARGET_ANTICLOCKWISE_DEG:
                        status = "RIGHT (PROPERLY FASTENED)"
                        status_color = (0, 255, 0)
                    elif cumulative_angle <= CLOCKWISE_FAULT_DEG:
                        status = "DEFAULTER: CLOCKWISE MOTION"
                        status_color = (0, 0, 255)
                    else:
                        status = "FASTENING IN PROGRESS..."
                        status_color = (0, 255, 255)
            else:
                if hand_entered_roi and status == "FASTENING IN PROGRESS...":
                    status = "DEFAULTER: INCOMPLETE / MISSED NUT"
                    status_color = (0, 0, 255)
                prev_angle = None

    x1, y1, x2, y2 = NUT_ROI
    cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 3)
    cv2.putText(frame, "NUT ZONE", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    cv2.rectangle(frame, (10, 10), (620, 110), (20, 20, 20), -1)
    cv2.putText(frame, f"STATUS: {status}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)
    cv2.putText(frame, f"Net Rotation: {cumulative_angle:.1f} deg | Time Left: {max(0, CYCLE_TIMEOUT_SEC - elapsed):.1f}s",
                (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    cv2.putText(frame, "Press 'R' to Reset Cycle | 'Q' to Quit", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("Assembly Line Nut Fastening QC", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        prev_angle = None
        cumulative_angle = 0.0
        status = "WAITING FOR WORKER"
        status_color = (255, 255, 0)
        cycle_start_time = time.time()
        hand_entered_roi = False

cap.release()
cv2.destroyAllWindows()