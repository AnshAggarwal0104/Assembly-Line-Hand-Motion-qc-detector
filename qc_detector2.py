import os
import time
import cv2
import mediapipe as mp
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class AssemblySequenceChecker:
    def __init__(self, screw_zones, expected_order, dwell_time=0.6):
        # screw_zones: dict mapping step_name -> (x1, y1, x2, y2) normalized [0.0, 1.0]
        self.screw_zones = screw_zones
        self.expected_order = expected_order
        self.dwell_time = dwell_time
        self.current_index = 0
        self.completed_steps = []
        self.active_zone = None
        self.zone_enter_time = None
        self.last_alert_time = 0.0

    def _point_in_zone(self, x, y, zone):
        x1, y1, x2, y2 = zone
        return x1 <= x <= x2 and y1 <= y <= y2

    def update(self, hand_xy, frame, save_dir="violations"):
        os.makedirs(save_dir, exist_ok=True)
        violation = None
        now = time.time()

        if hand_xy is None:
            self.active_zone = None
            self.zone_enter_time = None
            return None

        hx, hy = hand_xy
        matched_step = None
        for step_name, zone in self.screw_zones.items():
            if self._point_in_zone(hx, hy, zone):
                matched_step = step_name
                break

        if matched_step != self.active_zone:
            self.active_zone = matched_step
            self.zone_enter_time = now if matched_step is not None else None
            return None

        if matched_step is not None and (now - self.zone_enter_time) >= self.dwell_time:
            # Prevent repeated alerts while holding inside the same zone
            self.zone_enter_time = now + 9999.0

            if self.current_index >= len(self.expected_order):
                return None

            expected_step = self.expected_order[self.current_index]

            if matched_step == expected_step:
                self.completed_steps.append(matched_step)
                self.current_index += 1
            elif matched_step in self.completed_steps:
                violation = f"REVERSED_OR_REPEAT:{matched_step}"
            else:
                expected_pos = self.expected_order.index(matched_step)
                if expected_pos > self.current_index:
                    skipped = self.expected_order[self.current_index : expected_pos]
                    violation = f"SKIPPED:{','.join(skipped)}_BEFORE_{matched_step}"
                else:
                    violation = f"WRONG_SEQUENCE:GOT_{matched_step}_EXPECTED_{expected_step}"

        if violation and (now - self.last_alert_time) > 2.0:
            self.last_alert_time = now
            filename = os.path.join(
                save_dir, f"defaulter_{int(now)}_{violation.replace(':', '_')}.jpg"
            )
            cv2.imwrite(filename, frame)
            return violation, filename

        return None


def main():
    model_path = hf_hub_download(
        repo_id="litert-community/MediaPipe-HandLandmarker-Full",
        filename="hand_landmarker.task",
    )

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    screw_zones = {
        "BOLT_1": (0.20, 0.30, 0.38, 0.50),
        "BOLT_2": (0.55, 0.30, 0.73, 0.50),
        "LIGHT_CHECK": (0.35, 0.60, 0.65, 0.85),
    }
    expected_order = ["BOLT_1", "BOLT_2", "LIGHT_CHECK"]

    cap = cv2.VideoCapture(0)
    checker = AssemblySequenceChecker(screw_zones, expected_order, dwell_time=0.5)

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start_ms = int(time.time() * 1000)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000) - start_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            hand_xy = None
            if result.hand_landmarks:
                # Landmark 9 is middle MCP (stable hand center)
                lm = result.hand_landmarks[0][9]
                hand_xy = (lm.x, lm.y)
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 10, (0, 255, 255), -1)

            for name, (x1, y1, x2, y2) in screw_zones.items():
                pt1, pt2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
                cv2.rectangle(frame, pt1, pt2, (255, 200, 0), 2)
                cv2.putText(
                    frame,
                    name,
                    (pt1[0], pt1[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 200, 0),
                    2,
                )

            event = checker.update(hand_xy, frame)
            if event:
                reason, img_path = event
                print(f"[ALERT] {reason} -> Saved {img_path}")

            status = (
                f"Next: {checker.expected_order[checker.current_index]}"
                if checker.current_index < len(checker.expected_order)
                else "DONE (Press 'r' to reset)"
            )
            cv2.putText(
                frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2
            )
            cv2.imshow("Assembly Motion Monitor", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                checker.current_index = 0
                checker.completed_steps.clear()
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()