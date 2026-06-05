"""
양손 랜드마크 그물망 + 물 출렁임 VFX
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
박수 감지 → 42개 랜드마크로 다이아몬드 그물 생성
          → 셀 안 = 물처럼 출렁이는 실시간 이미지
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
실행: python vfx_mesh.py
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import os
import time

# ── 설정 ─────────────────────────────────────────────────────────────────────
TASK_PATH     = r"C:\Users\seoyeon\PycharmProjects\gogoraney\reels_chainsoman\hand_landmarker.task"
WEBCAM        = 0
CLAP_DIST     = 0.13
CLAP_RATIO    = 1.45
CLAP_COOLDOWN = 0.5
DECAY         = 0.92
WAVE_SPEED    = 4.0
WAVE_AMP      = 45
# ─────────────────────────────────────────────────────────────────────────────

HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


def palm_xy(lms):
    return (lms[0].x + lms[9].x) / 2, (lms[0].y + lms[9].y) / 2


def to_px(lms, fw, fh):
    return np.array([(int(lm.x * fw), int(lm.y * fh)) for lm in lms], dtype=np.int32)


# ── 셀 마스크 ─────────────────────────────────────────────────────────────────

def build_cell_mask(L: np.ndarray, R: np.ndarray, fw: int, fh: int) -> np.ndarray:
    mask = np.zeros((fh, fw), dtype=np.uint8)
    for i in range(min(len(L), len(R)) - 1):
        quad = np.array([L[i], R[i], R[i + 1], L[i + 1]], dtype=np.int32)
        cv2.fillConvexPoly(mask, quad, 255)
    return mask


# ── 물 출렁임 변위장 ──────────────────────────────────────────────────────────

def make_water_map(fw: int, fh: int, t: float):
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    dx = (np.sin(xx / 38.0 + t * 3.1) * 9
        + np.sin(yy / 28.0 + t * 2.4) * 6
        + np.sin((xx + yy) / 52.0 + t * 1.9) * 4)
    dy = (np.cos(yy / 32.0 + t * 2.7) * 9
        + np.cos(xx / 42.0 + t * 3.3) * 6
        + np.cos((xx - yy) / 48.0 + t * 2.2) * 4)
    map_x = np.clip(xx + dx, 0, fw - 1)
    map_y = np.clip(yy + dy, 0, fh - 1)
    return map_x, map_y


def make_wave_map(L: np.ndarray, R: np.ndarray, fw: int, fh: int, t: float):
    lc = L.mean(axis=0).astype(float)
    rc = R.mean(axis=0).astype(float)
    axis     = rc - lc
    axis_len = np.linalg.norm(axis) + 1e-6
    axis_n   = axis / axis_len
    perp     = np.array([-axis_n[1], axis_n[0]], dtype=float)
    yy, xx   = np.mgrid[0:fh, 0:fw].astype(np.float32)
    dx       = xx - lc[0]
    dy       = yy - lc[1]
    proj     = np.clip((dx * axis_n[0] + dy * axis_n[1]) / axis_len, 0.0, 1.0)
    envelope = 1.0 - np.abs(proj - 0.5) * 2.0
    wave     = np.sin(proj * np.pi * 5.0 - t * WAVE_SPEED) * envelope
    map_x    = np.clip(xx + wave * perp[0] * WAVE_AMP, 0, fw - 1)
    map_y    = np.clip(yy + wave * perp[1] * WAVE_AMP, 0, fh - 1)
    return map_x, map_y


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(WEBCAM)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=TASK_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.6,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    clap_env  = 0.0
    in_clap   = False
    last_clap = 0.0
    prev_dist = None
    t         = 0.0
    writer    = None
    recording = False

    print("[vfx_mesh] 실행 중... 두 손을 모았다가 벌리세요.")
    print("  r = 녹화 시작/중지  |  q = 종료")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        # ── 손 감지 ──────────────────────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts     = int(time.time() * 1000)
        res    = detector.detect_for_video(mp_img, ts)

        hands: dict = {}
        if res.hand_landmarks and res.handedness:
            for lm_list, handed in zip(res.hand_landmarks, res.handedness):
                hands[handed[0].category_name] = lm_list

        L_lms = hands.get("Left")
        R_lms = hands.get("Right")

        # ── 박수 감지 ─────────────────────────────────────────────────────────
        now = time.time()
        if L_lms and R_lms:
            lc   = palm_xy(L_lms)
            rc   = palm_xy(R_lms)
            dist = float(np.hypot(rc[0] - lc[0], rc[1] - lc[1]))
            if prev_dist is not None:
                if dist < CLAP_DIST:
                    in_clap = True
                if in_clap and dist > CLAP_DIST * CLAP_RATIO:
                    if (now - last_clap) > CLAP_COOLDOWN:
                        clap_env  = 1.0
                        last_clap = now
                        print(f"  CLAP!")
                    in_clap = False
            prev_dist = dist
        else:
            prev_dist = None

        # ── 감쇠 ─────────────────────────────────────────────────────────────
        clap_env = max(clap_env * DECAY, 0.0)
        if clap_env < 0.004:
            clap_env = 0.0
        t += 0.04

        # ── 렌더링 ───────────────────────────────────────────────────────────
        output = frame.copy()

        if L_lms and R_lms:
            L_pts = to_px(L_lms, fw, fh)
            R_pts = to_px(R_lms, fw, fh)

            # 물 출렁임 변위장
            wx, wy = make_water_map(fw, fh, t)

            # 박수 후: 큰 파도 합산
            if clap_env > 0.01:
                bx, by = make_wave_map(
                    L_pts.astype(float), R_pts.astype(float), fw, fh, t
                )
                yy_b, xx_b = np.mgrid[0:fh, 0:fw].astype(np.float32)
                wx = np.clip(wx + (bx - xx_b) * clap_env, 0, fw - 1)
                wy = np.clip(wy + (by - yy_b) * clap_env, 0, fh - 1)

            water = cv2.remap(frame, wx, wy, cv2.INTER_LINEAR)

            # 셀 마스크: 다이아몬드 칸 안쪽만 물 이미지
            mask = build_cell_mask(L_pts, R_pts, fw, fh)
            output[mask > 0] = water[mask > 0]

            # 랜드마크 점만 (선 없음)
            for pt in L_pts:
                cv2.circle(output, tuple(pt), 2, (160, 255, 160), -1)
            for pt in R_pts:
                cv2.circle(output, tuple(pt), 2, (160, 210, 255), -1)

        # ── 녹화 ─────────────────────────────────────────────────────────────
        if recording and writer is not None:
            writer.write(output)

        # ── HUD ──────────────────────────────────────────────────────────────
        if recording:
            cv2.circle(output, (18, 18), 7, (0, 0, 220), -1)
            cv2.putText(output, "REC", (30, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
        else:
            cv2.putText(output, "r:rec  q:quit", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 70, 70), 1)

        cv2.imshow("Hand Mesh VFX", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            if not recording:
                save_path = os.path.join(
                    os.path.expanduser("~"), "Downloads",
                    f"mesh_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                )
                writer = cv2.VideoWriter(
                    save_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (fw, fh)
                )
                recording = True
                print(f"  [녹화 시작] {save_path}")
            else:
                recording = False
                writer.release()
                writer = None
                print("  [녹화 중지] 저장 완료")

    if recording and writer is not None:
        writer.release()
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("[vfx_mesh] 종료")


if __name__ == "__main__":
    main()
