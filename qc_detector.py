import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import time
import sqlite3
import os
import urllib.request
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox

# --- 1. Operator Check-In Window ---
def get_operator_details():
    operator_data = {}

    root = tk.Tk()
    root.title("Assembly Station Operator Check-In")
    root.geometry("380x270")
    root.resizable(False, False)
    root.configure(bg="#1e1e1e")

    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (380 // 2)
    y = (root.winfo_screenheight() // 2) - (270 // 2)
    root.geometry(f"+{x}+{y}")

    style = ttk.Style()
    style.theme_use("clam")

    tk.Label(
        root, text="STATION-01 OPERATOR LOGIN",
        font=("Segoe UI", 12, "bold"), bg="#1e1e1e", fg="#00e676"
    ).pack(pady=(18, 12))

    form_frame = tk.Frame(root, bg="#1e1e1e")
    form_frame.pack(padx=25, fill="x")

    tk.Label(form_frame, text="Employee ID:", font=("Segoe UI", 10), bg="#1e1e1e", fg="#ffffff").grid(row=0, column=0, sticky="w", pady=6)
    emp_id_var = tk.StringVar()
    emp_id_entry = tk.Entry(form_frame, textvariable=emp_id_var, font=("Segoe UI", 10), width=22)
    emp_id_entry.grid(row=0, column=1, pady=6, padx=(10, 0))
    emp_id_entry.focus()

    tk.Label(form_frame, text="Operator Name:", font=("Segoe UI", 10), bg="#1e1e1e", fg="#ffffff").grid(row=1, column=0, sticky="w", pady=6)
    emp_name_var = tk.StringVar()
    emp_name_entry = tk.Entry(form_frame, textvariable=emp_name_var, font=("Segoe UI", 10), width=22)
    emp_name_entry.grid(row=1, column=1, pady=6, padx=(10, 0))

    tk.Label(form_frame, text="Shift:", font=("Segoe UI", 10), bg="#1e1e1e", fg="#ffffff").grid(row=2, column=0, sticky="w", pady=6)
    shift_var = tk.StringVar(value="Shift A (06:00 - 14:00)")
    shift_combo = ttk.Combobox(
        form_frame,
        textvariable=shift_var,
        values=[
            "Shift A (06:00 - 14:00)",
            "Shift B (14:00 - 22:00)",
            "Shift C (22:00 - 06:00)"
        ],
        state="readonly",
        width=20
    )
    shift_combo.grid(row=2, column=1, pady=6, padx=(10, 0))

    def on_start(event=None):
        emp_id = emp_id_var.get().strip().upper()
        emp_name = emp_name_var.get().strip().title()
        shift = shift_var.get()

        if not emp_id or not emp_name:
            messagebox.showwarning("Missing Details", "Please enter both Employee ID and Operator Name.")
            return

        operator_data["employee_id"] = emp_id
        operator_data["employee_name"] = emp_name
        operator_data["shift"] = shift
        root.destroy()

    root.bind("<Return>", on_start)

    tk.Button(
        root, text="START QC CAMERA", command=on_start,
        font=("Segoe UI", 10, "bold"), bg="#00c853", fg="#000000",
        activebackground="#00e676", relief="flat", padx=16, pady=6, cursor="hand2"
    ).pack(pady=18)

    root.mainloop()
    return operator_data


operator = get_operator_details()
if not operator:
    exit()

# --- 2. Setup Database & Snapshot Directory ---
os.makedirs("defaulter_snapshots", exist_ok=True)
conn = sqlite3.connect("assembly_qc.db")
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS cycle_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        station_id TEXT,
        employee_id TEXT,
        employee_name TEXT,
        shift TEXT,
        status TEXT,
        reason TEXT,
        completed_bolts INTEGER,
        snapshot_path TEXT
    )
""")
conn.commit()

# --- 3. Initialize MediaPipe HandLandmarker & ArUco Detector ---
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

# --- 4. Bolt Configurations (Relative Offsets in Marker Units + Fixed Fallback) ---
# Offset (dx, dy) is scaled by detected ArUco marker pixel width so distance adapts to camera depth
BOLT_ZONES = [
    {"id": 1, "name": "BOLT 1", "rel_offset": (-1.4, -0.3), "fixed_roi": (120, 165, 250, 295), "roi": (120, 165, 250, 295), "angle": 0.0, "done": False},
    {"id": 2, "name": "BOLT 2", "rel_offset": (1.4, -0.3),  "fixed_roi": (390, 165, 520, 295), "roi": (390, 165, 520, 295), "angle": 0.0, "done": False},
    {"id": 3, "name": "BOLT 3", "rel_offset": (0.0, 1.3),   "fixed_roi": (255, 320, 385, 450), "roi": (255, 320, 385, 450), "angle": 0.0, "done": False},
]

TARGET_ANTICLOCKWISE_DEG = 160.0
CLOCKWISE_FAULT_DEG = -75.0
CYCLE_TIMEOUT_SEC = 30.0
PINCH_DIST_THRESHOLD = 0.09

use_aruco_tracking = True
marker_detected = False
current_bolt_idx = 0
prev_angle = None
cycle_status = "IN PROGRESS"
cycle_reason = "Follow sequence: Bolt 1 -> Bolt 2 -> Bolt 3"
status_color = (0, 255, 255)
cycle_start_time = time.time()
cycle_logged = False

def update_bolt_rois_from_aruco(frame):
    """Detects ArUco Marker 0 and transforms bolt ROIs relative to part pose."""
    global marker_detected
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco_detector.detectMarkers(gray)

    if ids is not None and 0 in ids.flatten():
        idx = list(ids.flatten()).index(0)
        pts = corners[idx][0]  # Top-left, Top-right, Bottom-right, Bottom-left
        cv2.polylines(frame, [pts.astype(int)], True, (255, 0, 255), 2)

        center = pts.mean(axis=0)
        top_vec = pts[1] - pts[0]
        marker_size = np.linalg.norm(top_vec)
        part_angle = math.atan2(top_vec[1], top_vec[0])

        box_half = int(max(45, marker_size * 0.55))
        cos_a, sin_a = math.cos(part_angle), math.sin(part_angle)

        for b in BOLT_ZONES:
            ox, oy = b["rel_offset"]
            rx = (ox * cos_a - oy * sin_a) * marker_size
            ry = (ox * sin_a + oy * cos_a) * marker_size
            bx = int(center[0] + rx)
            by = int(center[1] + ry)
            b["roi"] = (bx - box_half, by - box_half, bx + box_half, by + box_half)

        marker_detected = True
    else:
        marker_detected = False

def get_hand_metrics(landmarks, w, h):
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]

    x1, y1 = wrist.x * w, wrist.y * h
    x2, y2 = middle_mcp.x * w, middle_mcp.y * h
    angle_deg = math.degrees(math.atan2(y1 - y2, x2 - x1))

    pinch_dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
    is_gripping = pinch_dist < PINCH_DIST_THRESHOLD

    tool_point = (int(index_tip.x * w), int(index_tip.y * h))
    return angle_deg, tool_point, is_gripping

def is_inside(pt, roi):
    return roi[0] <= pt[0] <= roi[2] and roi[1] <= pt[1] <= roi[3]

def log_cycle(frame, status, reason, completed):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    snap_path = ""
    if status == "DEFAULTER":
        snap_path = f"defaulter_snapshots/{operator['employee_id']}_{int(time.time())}.jpg"
        cv2.imwrite(snap_path, frame)
    cursor.execute(
        """INSERT INTO cycle_logs
           (timestamp, station_id, employee_id, employee_name, shift, status, reason, completed_bolts, snapshot_path)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            ts, "STATION-01",
            operator["employee_id"], operator["employee_name"], operator["shift"],
            status, reason, completed, snap_path
        )
    )
    conn.commit()

def reset_cycle():
    global current_bolt_idx, prev_angle, cycle_status, cycle_reason, status_color, cycle_start_time, cycle_logged
    for b in BOLT_ZONES:
        b["angle"] = 0.0
        b["done"] = False
    current_bolt_idx = 0
    prev_angle = None
    cycle_status = "IN PROGRESS"
    cycle_reason = "Follow sequence: Bolt 1 -> 2 -> 3"
    status_color = (0, 255, 255)
    cycle_start_time = time.time()
    cycle_logged = False

cap = cv2.VideoCapture(0)
start_ms = int(time.time() * 1000)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Update Bolt ROI positions
    if use_aruco_tracking:
        update_bolt_rois_from_aruco(frame)
    else:
        marker_detected = False
        for b in BOLT_ZONES:
            b["roi"] = b["fixed_roi"]

    active_tracking = (not use_aruco_tracking) or marker_detected

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect_for_video(mp_image, int(time.time() * 1000) - start_ms)

    elapsed = time.time() - cycle_start_time

    if active_tracking and cycle_status == "IN PROGRESS" and elapsed > CYCLE_TIMEOUT_SEC:
        cycle_status = "DEFAULTER"
        cycle_reason = f"Missed Bolts (Timeout at Bolt {current_bolt_idx + 1})"
        status_color = (0, 0, 255)

    if results.hand_landmarks:
        lm = results.hand_landmarks[0]
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        for s, e in HAND_CONNECTIONS:
            cv2.line(frame, pts[s], pts[e], (200, 200, 200), 1)

        curr_angle, tool_pt, is_gripping = get_hand_metrics(lm, w, h)
        cv2.circle(frame, tool_pt, 8, (0, 255, 0) if is_gripping else (255, 165, 0), -1)

        if active_tracking and cycle_status == "IN PROGRESS":
            active_bolt = BOLT_ZONES[current_bolt_idx]

            for idx, b in enumerate(BOLT_ZONES):
                if idx != current_bolt_idx and not b["done"] and is_inside(tool_pt, b["roi"]):
                    cycle_status = "DEFAULTER"
                    cycle_reason = f"Wrong Sequence: Touched {b['name']} before {active_bolt['name']}"
                    status_color = (0, 0, 255)

            if is_inside(tool_pt, active_bolt["roi"]) and cycle_status == "IN PROGRESS":
                if is_gripping and prev_angle is not None:
                    delta = curr_angle - prev_angle
                    if delta > 180:
                        delta -= 360
                    elif delta < -180:
                        delta += 360

                    if abs(delta) > 1.5:
                        active_bolt["angle"] += delta

                    if active_bolt["angle"] >= TARGET_ANTICLOCKWISE_DEG:
                        active_bolt["done"] = True
                        current_bolt_idx += 1
                        prev_angle = None
                        if current_bolt_idx >= len(BOLT_ZONES):
                            cycle_status = "RIGHT"
                            cycle_reason = "All 3 Bolts Fastened Anti-Clockwise"
                            status_color = (0, 255, 0)
                    elif active_bolt["angle"] <= CLOCKWISE_FAULT_DEG:
                        cycle_status = "DEFAULTER"
                        cycle_reason = f"Clockwise Rotation on {active_bolt['name']}"
                        status_color = (0, 0, 255)

                prev_angle = curr_angle if is_gripping else None
            else:
                prev_angle = None

    if cycle_status in ["RIGHT", "DEFAULTER"] and not cycle_logged:
        completed_count = sum(1 for b in BOLT_ZONES if b["done"])
        log_cycle(frame, cycle_status, cycle_reason, completed_count)
        cycle_logged = True

    # Draw Bolt ROIs if part is visible (or fixed mode is active)
    if active_tracking:
        for idx, b in enumerate(BOLT_ZONES):
            bx1, by1, bx2, by2 = b["roi"]
            if b["done"]:
                b_color = (0, 255, 0)
            elif idx == current_bolt_idx and cycle_status == "IN PROGRESS":
                b_color = (0, 255, 255)
            else:
                b_color = (150, 150, 150)

            cv2.rectangle(frame, (bx1, by1), (bx2, by2), b_color, 2)
            cv2.putText(frame, f"{b['name']}: {int(b['angle'])} deg", (bx1, by1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, b_color, 2)
    else:
        cv2.putText(frame, "ALIGN ARUCO MARKER (ID 0) IN FRAME OR PRESS 'M' FOR FIXED ZONES",
                    (30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)

    # Top Telemetry & Operator Banner
    mode_label = "ARUCO DYNAMIC" if use_aruco_tracking else "FIXED ZONES"
    cv2.rectangle(frame, (10, 10), (630, 130), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"OPERATOR: {operator['employee_id']} ({operator['employee_name']}) | {operator['shift']}",
        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1
    )
    cv2.putText(frame, f"VERDICT: {cycle_status}", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(
        frame, f"{cycle_reason} | Mode: {mode_label} | Time: {max(0, CYCLE_TIMEOUT_SEC - elapsed):.1f}s",
        (20, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1
    )
    cv2.putText(frame, "Press 'R': Reset | 'M': Toggle ArUco/Fixed Mode | 'Q': Quit", (20, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Plant Assembly QC System", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        reset_cycle()
    elif key == ord('m'):
        use_aruco_tracking = not use_aruco_tracking

cap.release()
cv2.destroyAllWindows()
conn.close()