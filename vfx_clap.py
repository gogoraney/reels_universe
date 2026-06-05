"""
손 박수 감지 → 실시간 텍스처 캐스케이드 VFX
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
설치: pip install mediapipe opencv-python numpy
실행: python vfx_clap.py
조작: 두 손을 모았다가 벌리면 이펙트 발동 / q 종료
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from collections import deque
import os
import time

# ── 설정 ─────────────────────────────────────────────────────────────────────
TASK_PATH      = r"C:\Users\seoyeon\PycharmProjects\gogoraney\reels_chainsoman\hand_landmarker.task"
WEBCAM         = 0       # 카메라 번호 (안 되면 1 로 바꿔보기)
ECHO_FRAMES    = 25      # 에코 레이어 수 (많을수록 잔상 길어짐)
ECHO_DECAY     = 0.6    # 에코 소멸 속도 (0.7=빠름 / 0.95=느림)
MAX_SCALE      = 0.12    # 손 벌릴 때 레이어 최대 확대량
CLAP_DIST      = 0.13    # 박수 인식 거리 (손이 이 거리보다 가까우면 "클랩 예비")
CLAP_RATIO     = 1.45    # 이 비율 이상 벌어지면 "클랩 발동"
CLAP_COOLDOWN  = 0.2     # 다음 박수 최소 간격(초)
GLOW_INTENSITY = 1.2     # 발광 강도 (1.0 = 없음)
# ─────────────────────────────────────────────────────────────────────────────

# 손가락 연결선 (랜드마크 인덱스 쌍) — 직접 그리기용
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


def palm_xy(landmarks):
    """손목(0) + 중지MCP(9) 중간점 → 팜 중심 (0~1 정규화)"""
    wrist   = landmarks[0]   # WRIST
    mid_mcp = landmarks[9]   # MIDDLE_FINGER_MCP
    return (wrist.x + mid_mcp.x) / 2, (wrist.y + mid_mcp.y) / 2


def warp(frame: np.ndarray, scale: float,
         tx: float, ty: float, angle: float) -> np.ndarray:
    """프레임을 중심 기준으로 이동/확대/회전"""
    h, w = frame.shape[:2]
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[0, 2] += tx * w
    M[1, 2] += ty * h
    return cv2.warpAffine(
        frame, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def add_glow(frame: np.ndarray, intensity: float) -> np.ndarray:
    """발광 효과: 블러 레이어를 원본에 additive 합성"""
    blur = cv2.GaussianBlur(frame, (21, 21), 0)
    glow = cv2.addWeighted(frame, 1.0, blur, intensity - 1.0, 0)
    return np.clip(glow, 0, 255).astype(np.uint8)


def draw_hud(frame, spread, clap_env, clap_ready):
    h, w = frame.shape[:2]

    # 박수 준비 표시
    if clap_ready:
        cv2.putText(frame, "* CLAP!", (w // 2 - 80, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 80, 255), 4)

    # 엔벨로프 바
    bar_w = int(clap_env * 220)
    cv2.rectangle(frame, (12, 18), (12 + bar_w, 36), (0, 220, 100), -1)
    cv2.rectangle(frame, (12, 18), (232, 36), (150, 150, 150), 1)

    # 수치
    cv2.putText(frame, f"spread:{spread:.2f}  env:{clap_env:.2f}",
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    cv2.putText(frame, "q: quit", (w - 90, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)


def draw_landmarks_cv(frame, landmarks, fw, fh):
    """mp.solutions 없이 OpenCV로 직접 랜드마크 그리기"""
    pts = [(int(lm.x * fw), int(lm.y * fh)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 220, 80), 1)
    for pt in pts:
        cv2.circle(frame, pt, 3, (255, 255, 255), -1)


def main():
    cap = cv2.VideoCapture(WEBCAM)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)

    # ── 새 MediaPipe Tasks API ────────────────────────────────────────────────
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=TASK_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.6,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    buf: deque = deque(maxlen=ECHO_FRAMES)

    # 상태 변수
    clap_env   = 0.0
    in_clap    = False
    last_clap  = 0.0
    prev_dist  = None
    velocity   = 0.0
    writer     = None
    recording  = False

    print("[vfx_clap] 실행 중... 웹캠 앞에서 두 손을 모았다가 벌리세요.")
    print("  r = 녹화 시작/중지  |  q = 종료")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        # ── 손 감지 (Tasks API) ───────────────────────────────────────────────
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = int(time.time() * 1000)
        res       = detector.detect_for_video(mp_image, timestamp)

        hands: dict[str, tuple] = {}
        if res.hand_landmarks and res.handedness:
            for lm_list, handed_list in zip(res.hand_landmarks, res.handedness):
                label = handed_list[0].category_name   # "Left" | "Right"
                hands[label] = palm_xy(lm_list)
                draw_landmarks_cv(frame, lm_list, fw, fh)

        L = hands.get("Left")
        R = hands.get("Right")

        # ── 거리 / 속도 / 박수 감지 ──────────────────────────────────────────
        spread  = 0.0
        dx_hand = 0.0
        dy_hand = 0.0
        now     = time.time()

        if L and R:
            dx_hand = R[0] - L[0]
            dy_hand = R[1] - L[1]
            dist    = float(np.hypot(dx_hand, dy_hand))
            spread  = min(dist * 2.4, 1.0)

            if prev_dist is not None:
                velocity = dist - prev_dist

            # 박수 상태머신
            if dist < CLAP_DIST:
                in_clap = True
            if in_clap and dist > CLAP_DIST * CLAP_RATIO:
                if (now - last_clap) > CLAP_COOLDOWN:
                    clap_env  = 1.0
                    last_clap = now
                    print(f"  CLAP! spread={spread:.2f}")
                in_clap = False

            prev_dist = dist
        else:
            prev_dist = None
            velocity  = 0.0

        # ── 엔벨로프 감쇠 ────────────────────────────────────────────────────
        clap_env = max(clap_env * ECHO_DECAY, 0.0)
        if clap_env < 0.005:
            clap_env = 0.0

        # ── 현재 프레임을 버퍼에 추가 ────────────────────────────────────────
        buf.appendleft(frame.copy())

        # ── 에코 레이어 합성 ─────────────────────────────────────────────────
        output = frame.astype(np.float32)   # 베이스: 라이브 카메라

        n = len(buf)
        for i, echo in enumerate(reversed(list(buf))):
            if i == 0:
                continue            # 현재 프레임은 베이스에 이미 있음

            depth = i / max(n - 1, 1)   # 0(최신) → 1(가장 오래된)

            # 오래된 프레임일수록 더 크게, 더 많이 이동, 더 많이 회전
            scale = 1.0 + spread * MAX_SCALE * depth
            tx    = dx_hand * 0.06 * depth
            ty    = dy_hand * 0.06 * depth
            angle = velocity * 18.0 * depth

            # 불투명도: 클랩 엔벨로프 × 깊이 감쇠
            alpha = clap_env * (ECHO_DECAY ** (i * 0.6)) * (1.0 - depth * 0.5)

            if alpha < 0.008:
                continue

            warped  = warp(echo, scale, tx, ty, angle).astype(np.float32)
            output += warped * alpha    # additive blending → 발광 느낌

        result = np.clip(output, 0, 255).astype(np.uint8)

        # ── 발광 후처리 ───────────────────────────────────────────────────────
        if clap_env > 0.05:
            intensity = 1.0 + (GLOW_INTENSITY - 1.0) * clap_env
            result = add_glow(result, intensity)

        # ── 손 위치 마커 ──────────────────────────────────────────────────────
        if L:
            px, py = int(L[0] * fw), int(L[1] * fh)
            cv2.circle(result, (px, py), 16, (255, 190, 0), -1)
            cv2.putText(result, "L", (px - 7, py + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        if R:
            px, py = int(R[0] * fw), int(R[1] * fh)
            cv2.circle(result, (px, py), 16, (0, 190, 255), -1)
            cv2.putText(result, "R", (px - 7, py + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

        # ── 녹화 ─────────────────────────────────────────────────────────────
        if recording and writer is not None:
            writer.write(result)

        # ── HUD ──────────────────────────────────────────────────────────────
        draw_hud(result, spread, clap_env, in_clap)
        if recording:
            cv2.circle(result, (18, 18), 7, (0, 0, 220), -1)
            cv2.putText(result, "REC", (30, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)

        cv2.imshow("Hand VFX", result)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            if not recording:
                save_path = os.path.join(
                    os.path.expanduser("~"), "Downloads",
                    f"clap_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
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
    print("[vfx_clap] 종료")


if __name__ == "__main__":
    main()
