"""
Real-time dual-hand tracker → OSC bridge for TouchDesigner.

Requirements:
    pip install mediapipe opencv-python python-osc numpy

OSC output channels (all at 127.0.0.1:9000):
    /hand/left/x        float  0-1  (normalised, -1 = not visible)
    /hand/left/y        float  0-1
    /hand/right/x       float  0-1
    /hand/right/y       float  0-1
    /hand/left/z        float  depth proxy (avg landmark z, negative = closer)
    /hand/right/z       float
    /hand/distance      float  0-1  euclidean dist between palm centres
    /hand/velocity      float  rate of change in distance (positive = moving apart)
    /hand/clap          int    1 on the frame a clap is detected, else 0
    /hand/spread        float  0-1  remapped distance useful for driving feedback amount
"""

import cv2
import mediapipe as mp
import numpy as np
from pythonosc import udp_client
import time

# ── Configuration ────────────────────────────────────────────────────────────
OSC_IP            = "127.0.0.1"
OSC_PORT          = 9000
CAMERA_INDEX      = 0
CLAP_ENTER_DIST   = 0.12   # hands this close → "about to clap"
CLAP_EXIT_FACTOR  = 1.4    # distance must grow to this × enter threshold to fire
CLAP_COOLDOWN_SEC = 0.5    # minimum seconds between clap events
# ─────────────────────────────────────────────────────────────────────────────

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)


def palm_centre(landmarks, w: int, h: int):
    """Return (nx, ny, nz) using wrist + mid-MCP as palm proxy, all normalised."""
    wrist   = landmarks[mp_hands.HandLandmark.WRIST]
    mid_mcp = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    nx = ((wrist.x + mid_mcp.x) / 2)
    ny = ((wrist.y + mid_mcp.y) / 2)
    nz = (wrist.z + mid_mcp.z) / 2
    return nx, ny, nz


def avg_landmark_z(landmarks) -> float:
    return float(np.mean([lm.z for lm in landmarks]))


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    detector = mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    prev_distance   = None
    in_clap_window  = False      # True while hands are within CLAP_ENTER_DIST
    last_clap_time  = 0.0
    prev_distance_t = time.time()

    print(f"[hand_tracker] Streaming OSC → {OSC_IP}:{OSC_PORT}  |  q to quit")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)                          # mirror for natural UX
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = detector.process(rgb)
        rgb.flags.writeable = True

        # ── Parse detected hands ──────────────────────────────────────────────
        hand_map: dict[str, tuple] = {}      # "Left"/"Right" → (nx, ny, nz)
        hand_z:   dict[str, float] = {}

        if results.multi_hand_landmarks and results.multi_handedness:
            for lm_set, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                label = handedness.classification[0].label   # "Left" | "Right"
                cx, cy, cz = palm_centre(lm_set.landmark, w, h)
                hand_map[label] = (cx, cy, cz)
                hand_z[label]   = avg_landmark_z(lm_set.landmark)

                mp_drawing.draw_landmarks(
                    frame, lm_set, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        left  = hand_map.get("Left")
        right = hand_map.get("Right")

        # ── Distance & velocity ───────────────────────────────────────────────
        distance = -1.0
        velocity = 0.0

        if left and right:
            dx = right[0] - left[0]
            dy = right[1] - left[1]
            distance = float(np.sqrt(dx * dx + dy * dy))

            now = time.time()
            dt  = max(now - prev_distance_t, 1e-6)

            if prev_distance is not None:
                velocity = (distance - prev_distance) / dt

            prev_distance   = distance
            prev_distance_t = now

        # ── Clap detection ────────────────────────────────────────────────────
        # Fires once when: hands were close → now moving apart past exit threshold
        clap = 0
        now  = time.time()

        if distance >= 0:
            if distance < CLAP_ENTER_DIST:
                in_clap_window = True
            elif in_clap_window and distance > CLAP_ENTER_DIST * CLAP_EXIT_FACTOR:
                if (now - last_clap_time) > CLAP_COOLDOWN_SEC:
                    clap          = 1
                    last_clap_time = now
                in_clap_window = False
        else:
            in_clap_window = False

        # ── Spread: smooth 0-1 useful as a feedback amount driver ─────────────
        spread = float(np.clip(distance * 2.5, 0.0, 1.0)) if distance >= 0 else 0.0

        # ── OSC send ──────────────────────────────────────────────────────────
        lx, ly = (left[0],  left[1])  if left  else (-1.0, -1.0)
        rx, ry = (right[0], right[1]) if right else (-1.0, -1.0)
        lz = hand_z.get("Left",  0.0)
        rz = hand_z.get("Right", 0.0)

        client.send_message("/hand/left/x",   float(lx))
        client.send_message("/hand/left/y",   float(ly))
        client.send_message("/hand/left/z",   float(lz))
        client.send_message("/hand/right/x",  float(rx))
        client.send_message("/hand/right/y",  float(ry))
        client.send_message("/hand/right/z",  float(rz))
        client.send_message("/hand/distance", float(distance))
        client.send_message("/hand/velocity", float(velocity))
        client.send_message("/hand/spread",   spread)
        client.send_message("/hand/clap",     clap)

        # ── Debug overlay ─────────────────────────────────────────────────────
        col_ok  = (0, 220, 80)
        col_bad = (60, 60, 200)
        col_clap= (0, 60, 255)

        cv2.putText(frame, f"dist: {distance:.3f}  vel: {velocity:+.3f}",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col_ok, 2)
        cv2.putText(frame, f"spread: {spread:.3f}  clap_win: {in_clap_window}",
                    (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col_ok, 2)

        if clap:
            cv2.putText(frame, "  CLAP!  ", (w // 2 - 100, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, col_clap, 5)

        if left:
            px, py = int(left[0] * w), int(left[1] * h)
            cv2.circle(frame, (px, py), 14, (255, 180, 0), -1)
            cv2.putText(frame, "L", (px - 7, py + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        if right:
            px, py = int(right[0] * w), int(right[1] * h)
            cv2.circle(frame, (px, py), 14, (0, 180, 255), -1)
            cv2.putText(frame, "R", (px - 7, py + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.imshow("Hand Tracker — OSC → TD", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[hand_tracker] stopped.")


if __name__ == "__main__":
    main()
