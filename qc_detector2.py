import json
import math
import os
import sqlite3
import time
import tkinter as tk
from datetime import datetime
from tkinter import messagebox, ttk

import cv2
import mediapipe as mp
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ZONES_FILE = "zones.json"
DB_FILE = "assembly_qc.db"
STATION_ID = "STATION-01"
SNAPSHOT_DIR = "defaulter_snapshots"

DEFAULT_ORDER = [
    "BOLT_1",
    "BOLT_2",
    "BOLT_3",
    "BOLT_4",
    "LIGHT_CHECK",
]

DEFAULT_ZONES = {
    "BOLT_1": (0.15, 0.25, 0.32, 0.45),
    "BOLT_2": (0.55, 0.25, 0.72, 0.45),
    "BOLT_3": (0.55, 0.55, 0.72, 0.75),
    "BOLT_4": (0.15, 0.55, 0.32, 0.75),
    "LIGHT_CHECK": (0.36, 0.40, 0.54, 0.62),
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Set to -1.0 if your webcam/mirroring inverts clockwise vs anticlockwise
ROTATION_SIGN = 1.0
TARGET_ROTATION_DEG = 90.0
EXPECTED_DIRECTION = "ANTICLOCKWISE"  # "ANTICLOCKWISE" or "CLOCKWISE"
MIRROR_CAMERA = True
PINCH_THRESHOLD_NORM = 0.075  # Tune ~0.06-0.10 depending on camera distance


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
        root,
        text=f"{STATION_ID} OPERATOR LOGIN",
        font=("Segoe UI", 12, "bold"),
        bg="#1e1e1e",
        fg="#00e676",
    ).pack(pady=(18, 12))

    form_frame = tk.Frame(root, bg="#1e1e1e")
    form_frame.pack(padx=25, fill="x")

    tk.Label(form_frame, text="Employee ID:", font=("Segoe UI", 10), bg="#1e1e1e", fg="#ffffff").grid(
        row=0, column=0, sticky="w", pady=6
    )
    emp_id_var = tk.StringVar()
    emp_id_entry = tk.Entry(form_frame, textvariable=emp_id_var, font=("Segoe UI", 10), width=22)
    emp_id_entry.grid(row=0, column=1, pady=6, padx=(10, 0))
    emp_id_entry.focus()

    tk.Label(form_frame, text="Operator Name:", font=("Segoe UI", 10), bg="#1e1e1e", fg="#ffffff").grid(
        row=1, column=0, sticky="w", pady=6
    )
    emp_name_var = tk.StringVar()
    emp_name_entry = tk.Entry(form_frame, textvariable=emp_name_var, font=("Segoe UI", 10), width=22)
    emp_name_entry.grid(row=1, column=1, pady=6, padx=(10, 0))

    tk.Label(form_frame, text="Shift:", font=("Segoe UI", 10), bg="#1e1e1e", fg="#ffffff").grid(
        row=2, column=0, sticky="w", pady=6
    )
    shift_var = tk.StringVar(value="Shift A (06:00 - 14:00)")
    shift_combo = ttk.Combobox(
        form_frame,
        textvariable=shift_var,
        values=[
            "Shift A (06:00 - 14:00)",
            "Shift B (14:00 - 22:00)",
            "Shift C (22:00 - 06:00)",
        ],
        state="readonly",
        width=20,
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
        root,
        text="START QC CAMERA",
        command=on_start,
        font=("Segoe UI", 10, "bold"),
        bg="#00c853",
        fg="#000000",
        activebackground="#00e676",
        relief="flat",
        padx=16,
        pady=6,
        cursor="hand2",
    ).pack(pady=18)

    root.mainloop()
    return operator_data


def init_db():
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS cycle_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            station_id TEXT,
            employee_id TEXT,
            employee_name TEXT,
            shift TEXT,
            status TEXT,
            reason TEXT,
            completed_steps INTEGER,
            snapshot_path TEXT
        )
        """
    )

    cursor.execute("PRAGMA table_info(cycle_logs)")
    columns = {row[1] for row in cursor.fetchall()}

    if "completed_steps" not in columns:
        cursor.execute("ALTER TABLE cycle_logs ADD COLUMN completed_steps INTEGER DEFAULT 0")
        if "completed_bolts" in columns:
            cursor.execute(
                "UPDATE cycle_logs SET completed_steps = completed_bolts WHERE completed_steps IS NULL"
            )

    conn.commit()
    return conn


def log_cycle(conn, operator, status, reason, completed_steps, snapshot_path=""):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO cycle_logs
           (timestamp, station_id, employee_id, employee_name, shift, status, reason, completed_steps, snapshot_path)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ts,
            STATION_ID,
            operator["employee_id"],
            operator["employee_name"],
            operator["shift"],
            status,
            reason,
            completed_steps,
            snapshot_path,
        ),
    )
    conn.commit()


def get_hand_angle_deg(landmarks, w, h):
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    x1, y1 = wrist.x * w, wrist.y * h
    x2, y2 = middle_mcp.x * w, middle_mcp.y * h
    return math.degrees(math.atan2(y1 - y2, x2 - x1))


def get_pinch_state(landmarks, w, h, threshold_norm=PINCH_THRESHOLD_NORM):
    thumb = landmarks[4]
    index = landmarks[8]
    dist = math.hypot(thumb.x - index.x, thumb.y - index.y)
    is_pinching = dist <= threshold_norm

    mid_x = (thumb.x + index.x) * 0.5
    mid_y = (thumb.y + index.y) * 0.5
    thumb_px = (int(thumb.x * w), int(thumb.y * h))
    index_px = (int(index.x * w), int(index.y * h))
    return is_pinching, (mid_x, mid_y), thumb_px, index_px, dist


def update_rotation_deg(curr_angle, prev_angle, accumulated_deg, deadband_deg=1.5):
    if prev_angle is None:
        return 0.0, accumulated_deg

    delta = curr_angle - prev_angle
    if delta > 180.0:
        delta -= 360.0
    elif delta < -180.0:
        delta += 360.0

    if abs(delta) <= deadband_deg:
        return 0.0, accumulated_deg

    accumulated_deg += delta
    return delta, accumulated_deg


class AssemblySequenceChecker:
    def __init__(
        self,
        screw_zones,
        expected_order,
        operator,
        conn=None,
        dwell_time=0.6,
        target_rotation_deg=TARGET_ROTATION_DEG,
        expected_direction=EXPECTED_DIRECTION,
        rotation_sign=ROTATION_SIGN,
    ):
        self.screw_zones = screw_zones
        self.expected_order = expected_order
        self.operator = operator
        self.conn = conn
        self.dwell_time = dwell_time
        self.target_rotation_deg = target_rotation_deg
        self.expected_direction = expected_direction
        self.rotation_sign = rotation_sign
        self.reset()

    def reset(self):
        self.current_index = 0
        self.completed_steps = []
        self.active_zone = None
        self.zone_enter_time = None
        self.zone_resolved = False
        self.prev_angle = None
        self.accumulated_deg = {name: 0.0 for name in self.screw_zones}
        self.last_alert_time = 0.0
        self.cycle_completed_logged = False

    def _point_in_zone(self, x, y, zone):
        x1, y1, x2, y2 = zone
        return x1 <= x <= x2 and y1 <= y <= y2

    def _save_violation(self, violation, frame, save_dir, now):
        if (now - self.last_alert_time) > 2.0:
            self.last_alert_time = now
            safe_reason = violation.replace(":", "_").replace(",", "-")
            emp_id = self.operator["employee_id"]
            filename = os.path.join(
                save_dir, f"{emp_id}_{int(now)}_{safe_reason}.jpg"
            )
            cv2.imwrite(filename, frame)
            if self.conn is not None:
                log_cycle(
                    self.conn,
                    self.operator,
                    "DEFAULTER",
                    violation,
                    len(self.completed_steps),
                    filename,
                )
            return violation, filename
        return None

    def update(
        self,
        hand_xy,
        frame,
        hand_angle_deg=None,
        is_pinching=False,
        save_dir=SNAPSHOT_DIR,
    ):
        os.makedirs(save_dir, exist_ok=True)
        now = time.time()

        if hand_xy is None:
            self.active_zone = None
            self.zone_enter_time = None
            self.zone_resolved = False
            self.prev_angle = None
            return None

        hx, hy = hand_xy
        matched_step = None
        for step_name in self.expected_order:
            zone = self.screw_zones.get(step_name)
            if zone and self._point_in_zone(hx, hy, zone):
                matched_step = step_name
                break

        if matched_step != self.active_zone:
            if self.active_zone is not None and not self.zone_resolved:
                self.accumulated_deg[self.active_zone] = 0.0
            self.active_zone = matched_step
            self.zone_enter_time = now if matched_step is not None else None
            self.zone_resolved = False
            self.prev_angle = (
                (hand_angle_deg * self.rotation_sign)
                if (hand_angle_deg is not None and is_pinching)
                else None
            )
            return None

        if matched_step is None or self.zone_resolved:
            self.prev_angle = (
                (hand_angle_deg * self.rotation_sign)
                if (hand_angle_deg is not None and is_pinching)
                else None
            )
            return None

        if self.current_index >= len(self.expected_order):
            if not self.cycle_completed_logged and self.conn is not None:
                log_cycle(
                    self.conn,
                    self.operator,
                    "RIGHT",
                    "All steps completed in sequence",
                    len(self.completed_steps),
                    "",
                )
                self.cycle_completed_logged = True
            return None

        expected_step = self.expected_order[self.current_index]

        # Sequence / skip / repeat check after brief dwell
        if matched_step != expected_step:
            if (now - self.zone_enter_time) >= self.dwell_time:
                self.zone_resolved = True
                if matched_step in self.completed_steps:
                    violation = f"REVERSED_OR_REPEAT:{matched_step}"
                else:
                    expected_pos = self.expected_order.index(matched_step)
                    if expected_pos > self.current_index:
                        skipped = self.expected_order[self.current_index : expected_pos]
                        violation = f"SKIPPED:{','.join(skipped)}_BEFORE_{matched_step}"
                    else:
                        violation = f"WRONG_SEQUENCE:GOT_{matched_step}_EXPECTED_{expected_step}"
                return self._save_violation(violation, frame, save_dir, now)
            return None

        # Non-bolt step (e.g., LIGHT_CHECK) uses dwell time
        if not matched_step.startswith("BOLT"):
            if (now - self.zone_enter_time) >= self.dwell_time:
                self.completed_steps.append(matched_step)
                self.current_index += 1
                self.zone_resolved = True
            return None

        # Bolt tightening rotation check (requires thumb + index pinch)
        if hand_angle_deg is not None:
            signed_angle = hand_angle_deg * self.rotation_sign
            if not is_pinching:
                self.prev_angle = None
                return None

            _, acc = update_rotation_deg(
                signed_angle,
                self.prev_angle,
                self.accumulated_deg.get(matched_step, 0.0),
            )
            self.accumulated_deg[matched_step] = acc
            self.prev_angle = signed_angle

            if abs(acc) >= self.target_rotation_deg:
                direction = "ANTICLOCKWISE" if acc > 0 else "CLOCKWISE"
                if direction == self.expected_direction:
                    self.completed_steps.append(matched_step)
                    self.current_index += 1
                    self.zone_resolved = True
                else:
                    self.accumulated_deg[matched_step] = 0.0
                    self.zone_resolved = True
                    violation = f"WRONG_DIRECTION:{direction}_ON_{matched_step}"
                    return self._save_violation(violation, frame, save_dir, now)

        return None


class ZoneCalibrator:
    def __init__(self, step_names):
        self.step_names = step_names
        self.step_idx = 0
        self.drawing = False
        self.start_pt = None
        self.current_pt = None
        self.boxes_px = {}

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (x, y)
            self.current_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.current_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.current_pt = (x, y)
            x1, y1 = min(self.start_pt[0], x), min(self.start_pt[1], y)
            x2, y2 = max(self.start_pt[0], x), max(self.start_pt[1], y)
            if (x2 - x1) > 15 and (y2 - y1) > 15:
                name = self.step_names[self.step_idx]
                self.boxes_px[name] = (x1, y1, x2, y2)
                if self.step_idx + 1 < len(self.step_names):
                    self.step_idx += 1

    def to_normalized(self, w, h):
        norm = {}
        for name, (x1, y1, x2, y2) in self.boxes_px.items():
            norm[name] = (
                max(0.0, min(1.0, x1 / w)),
                max(0.0, min(1.0, y1 / h)),
                max(0.0, min(1.0, x2 / w)),
                max(0.0, min(1.0, y2 / h)),
            )
        return norm


def load_zones():
    if os.path.exists(ZONES_FILE):
        with open(ZONES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if all(k in data for k in DEFAULT_ORDER):
            return {k: tuple(data[k]) for k in DEFAULT_ORDER}
        print(
            f"[INFO] {ZONES_FILE} does not match DEFAULT_ORDER; "
            "using DEFAULT_ZONES until you press 'c' and 's' to re-save."
        )
    return dict(DEFAULT_ZONES)


def save_zones(zones):
    with open(ZONES_FILE, "w", encoding="utf-8") as f:
        json.dump({k: list(v) for k, v in zones.items()}, f, indent=2)


def main():
    operator = get_operator_details()
    if not operator:
        return

    conn = init_db()

    model_path = hf_hub_download(
        repo_id="litert-community/MediaPipe-HandLandmarker-Full",
        filename="hand_landmarker.task",
    )

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    screw_zones = load_zones()
    expected_order = list(DEFAULT_ORDER)
    checker = AssemblySequenceChecker(
        screw_zones, expected_order, operator=operator, conn=conn, dwell_time=0.5
    )

    win_name = "Assembly Motion Monitor"
    cv2.namedWindow(win_name)

    mode = "FIX" if os.path.exists(ZONES_FILE) else "MARK"
    calibrator = ZoneCalibrator(expected_order)
    cv2.setMouseCallback(win_name, calibrator.on_mouse)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start_ms = int(time.time() * 1000)
        last_timestamp_ms = -1

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            if MIRROR_CAMERA:
                frame = cv2.flip(frame, 1)

            h, w, _ = frame.shape
            display = frame.copy()

            if mode == "MARK":
                target = expected_order[calibrator.step_idx]
                for name, (x1, y1, x2, y2) in calibrator.boxes_px.items():
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        display, name, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    )
                if calibrator.drawing and calibrator.start_pt and calibrator.current_pt:
                    cv2.rectangle(
                        display, calibrator.start_pt, calibrator.current_pt, (0, 255, 255), 2
                    )
                cv2.putText(
                    display,
                    f"MARK MODE - Drag box for: {target} ({calibrator.step_idx + 1}/{len(expected_order)})",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2,
                )
                cv2.putText(
                    display,
                    "Press 's'/ENTER to lock & start FIX | 'n' clear boxes | 'q' quit",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                )
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int(time.time() * 1000) - start_ms,
                )
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                hand_xy = None
                hand_angle_deg = None
                is_pinching = False

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(display, pts[a], pts[b], (0, 255, 255), 2)
                    for px, py in pts:
                        cv2.circle(display, (px, py), 3, (0, 255, 0), -1)

                    is_pinching, pinch_xy, thumb_px, index_px, _ = get_pinch_state(
                        landmarks, w, h
                    )
                    pinch_color = (0, 255, 0) if is_pinching else (0, 200, 255)
                    cv2.line(display, thumb_px, index_px, pinch_color, 3)
                    cv2.circle(display, thumb_px, 7, pinch_color, -1)
                    cv2.circle(display, index_px, 7, pinch_color, -1)

                    lm = landmarks[9]
                    hand_xy = pinch_xy if is_pinching else (lm.x, lm.y)
                    hand_angle_deg = get_hand_angle_deg(landmarks, w, h)
                    cv2.circle(display, (int(hand_xy[0] * w), int(hand_xy[1] * h)), 10, pinch_color, -1)
                else:
                    cv2.putText(
                        display, "HAND NOT DETECTED", (w - 260, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                    )

                for i, name in enumerate(expected_order):
                    x1, y1, x2, y2 = screw_zones[name]
                    pt1, pt2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
                    if name in checker.completed_steps:
                        color = (0, 255, 0)
                    elif i == checker.current_index:
                        color = (0, 255, 255)
                    else:
                        color = (255, 200, 0)
                    cv2.rectangle(display, pt1, pt2, color, 2)
                    label = name
                    if name.startswith("BOLT"):
                        label = f"{name}: {checker.accumulated_deg.get(name, 0.0):.0f} deg"
                    cv2.putText(
                        display, label, (pt1[0], pt1[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                    )

                event = checker.update(
                    hand_xy,
                    frame,
                    hand_angle_deg=hand_angle_deg,
                    is_pinching=is_pinching,
                )
                if event:
                    reason, img_path = event
                    print(f"[ALERT] {operator['employee_id']} - {reason} -> Saved {img_path}")

                next_label = (
                    f"Next: {expected_order[checker.current_index]}"
                    if checker.current_index < len(expected_order)
                    else "DONE - Press 'r' for next part"
                )
                pinch_status = "ON" if is_pinching else "OFF"
                cv2.putText(
                    display,
                    f"{operator['employee_id']} ({operator['employee_name']}) | {next_label} | PINCH: {pinch_status}",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.putText(
                    display,
                    f"{operator['shift']} | 'r' reset | 'c' re-mark | 'q' quit",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                )

            cv2.imshow(win_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("c") and mode == "FIX":
                calibrator = ZoneCalibrator(expected_order)
                cv2.setMouseCallback(win_name, calibrator.on_mouse)
                mode = "MARK"
                checker.reset()
                print("[INFO] Re-marking mode: drag boxes for all zones, then press 's'.")
            elif key == ord("n") and mode == "MARK":
                calibrator = ZoneCalibrator(expected_order)
                cv2.setMouseCallback(win_name, calibrator.on_mouse)
                print("[INFO] Cleared boxes.")
            elif key in (ord("s"), 13) and mode == "MARK":
                if len(calibrator.boxes_px) == len(expected_order):
                    screw_zones = calibrator.to_normalized(w, h)
                    save_zones(screw_zones)
                    checker.screw_zones = screw_zones
                    checker.reset()
                    mode = "FIX"
                    print(f"[INFO] Saved {ZONES_FILE} and started FIX mode.")
                else:
                    print(
                        f"[INFO] Mark all {len(expected_order)} zones first "
                        f"({len(calibrator.boxes_px)}/{len(expected_order)} done)."
                    )
            elif key == ord("r") and mode == "FIX":
                checker.reset()

    cap.release()
    cv2.destroyAllWindows()
    conn.close()


if __name__ == "__main__":
    main()