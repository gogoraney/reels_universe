"""
손바닥 사이 우주 + 빅뱅 파티클 VFX
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- 두 손이 보이면 손 사이 공간 = 완전 검정 (불투명도 100%)
- 그 안에서 별들이 항상 떠다님 (우주 배경)
- 박수 치면 빅뱅 폭발 + 사진 파티클
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
실행: python vfx_bigbang.py
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import random
import glob
import os
import time

# ── 설정 ─────────────────────────────────────────────────────────────────────
TASK_PATH     = r"C:\Users\seoyeon\PycharmProjects\gogoraney\reels_chainsoman\hand_landmarker.task"
WEBCAM        = 0

IMG_FOLDER    = r"C:\Users\seoyeon\PycharmProjects\gogoraney\reels_universe\particles"
IMG_SIZE      = 9       # 사진 파티클 크기(px) — 점의 3배

BURST_DOTS    = 35      # 박수 시 흰 점 수 (아주 조금)
BURST_IMGS    = 5       # 박수 시 사진 파티클 수
AMBIENT_RATE  = 1       # 프레임마다 생성되는 배경 별 수

CLAP_DIST     = 0.13
CLAP_RATIO    = 1.45
CLAP_COOLDOWN = 0.5
# ─────────────────────────────────────────────────────────────────────────────


# ── 이미지 로더 ───────────────────────────────────────────────────────────────

def load_image_pool(folder: str, size: int) -> list:
    pool = []
    if not folder or not os.path.isdir(folder):
        return pool
    for pat in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
        for path in glob.glob(os.path.join(folder, pat)):
            img = cv2.imread(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            s  = min(h, w)
            sq = img[(h-s)//2:(h-s)//2+s, (w-s)//2:(w-s)//2+s]
            pool.append(cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA))
    print(f"  이미지 {len(pool)}장 로드 ({size}px)")
    return pool


# ── 셀 마스크 (vfx_mesh 방식) ────────────────────────────────────────────────

def build_ellipse_mask(lc: tuple, rc: tuple, fw: int, fh: int) -> np.ndarray:
    """두 팜 중심(정규화 좌표)으로 타원 마스크 생성."""
    mask = np.zeros((fh, fw), dtype=np.uint8)
    cx = int((lc[0] + rc[0]) / 2 * fw)
    cy = int((lc[1] + rc[1]) / 2 * fh)
    dx = (rc[0] - lc[0]) * fw
    dy = (rc[1] - lc[1]) * fh
    dist = float(np.hypot(dx, dy))
    if dist < 10:
        return mask
    a     = max(int(dist * 0.68), 12)          # 장축 반지름
    b     = max(int(a * 0.52), 8)              # 단축 반지름 (납작한 타원)
    angle = float(np.degrees(np.arctan2(dy, dx)))
    cv2.ellipse(mask, (cx, cy), (a, b), angle, 0, 360, 255, -1)
    return mask


# ── 파티클 ────────────────────────────────────────────────────────────────────

class Particle:
    __slots__ = ("x","y","vx","vy","life","max_life","kind","img","size","trail")

    def __init__(self, x, y, vx, vy, life, kind, img=None, size=2):
        self.x, self.y   = float(x), float(y)
        self.vx, self.vy = float(vx), float(vy)
        self.life = self.max_life = int(life)
        self.kind, self.img, self.size = kind, img, size
        self.trail: list = []

    def update(self):
        self.trail.append((int(self.x), int(self.y)))
        if len(self.trail) > 6:
            self.trail.pop(0)
        self.x  += self.vx
        self.y  += self.vy
        self.vx *= 0.986
        self.vy *= 0.986
        self.life -= 1

    @property
    def alive(self): return self.life > 0

    @property
    def alpha(self): return self.life / self.max_life

    def draw(self, canvas: np.ndarray):
        px, py = int(self.x), int(self.y)
        ch, cw = canvas.shape[:2]

        if self.kind == "dot":
            br = int(255 * self.alpha)
            # size=1 → 단일 픽셀 (반지름 0), 잔상 없음
            if 0 <= px < cw and 0 <= py < ch:
                canvas[py, px] = (br, br, br)
            return

        elif self.kind == "img" and self.img is not None:
            ih, iw = self.img.shape[:2]
            x1, y1 = px - iw//2, py - ih//2
            x2, y2 = x1+iw, y1+ih
            fx1,fy1 = max(0,x1), max(0,y1)
            fx2,fy2 = min(cw,x2), min(ch,y2)
            ix1,iy1 = fx1-x1, fy1-y1
            ix2,iy2 = ix1+(fx2-fx1), iy1+(fy2-fy1)
            if fx2>fx1 and fy2>fy1 and ix2>ix1 and iy2>iy1:
                a   = self.alpha
                roi = canvas[fy1:fy2, fx1:fx2].astype(np.float32)
                pat = self.img[iy1:iy2, ix1:ix2].astype(np.float32)
                canvas[fy1:fy2, fx1:fx2] = (roi*(1-a) + pat*a).astype(np.uint8)


# ── 파티클 생성 ───────────────────────────────────────────────────────────────

def spawn_bigbang(pool: list, cx: int, cy: int):
    """박수 중심에서 흰 점만 폭발 — 사진은 별 흐름에 섞임."""
    for _ in range(BURST_DOTS):
        ang  = random.uniform(0, 6.2832)
        spd  = random.uniform(1.5, 13.0)
        life = random.randint(55, 210)
        pool.append(Particle(cx, cy,
                             np.cos(ang)*spd, np.sin(ang)*spd,
                             life, "dot", size=1))


def spawn_stars(pool: list, img_pool: list, cx: int, cy: int, radius: int):
    """별처럼 떠다니는 점 생성. 5번 중 1번꼴로 사진 파티클 섞임."""
    for _ in range(AMBIENT_RATE):
        angle = random.uniform(0, 6.2832)
        r     = random.uniform(0, radius)
        x     = cx + np.cos(angle) * r
        y     = cy + np.sin(angle) * r
        vx    = random.uniform(-0.3, 0.3)
        vy    = random.uniform(-0.3, 0.3)
        life  = random.randint(160, 480)
        if img_pool and random.random() < 0.20:
            pool.append(Particle(x, y, vx, vy, life, "img",
                                 img=random.choice(img_pool), size=IMG_SIZE))
        else:
            pool.append(Particle(x, y, vx, vy, life, "dot", size=1))


# ── 팜 중심 ───────────────────────────────────────────────────────────────────

def palm_xy(lms):
    return (lms[0].x + lms[9].x) / 2, (lms[0].y + lms[9].y) / 2


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(IMG_FOLDER, exist_ok=True)
    img_pool = load_image_pool(IMG_FOLDER, IMG_SIZE)
    if not img_pool:
        print(f"  [참고] {IMG_FOLDER} 에 사진 넣으면 사진 파티클도 나옵니다.")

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

    particles: list[Particle] = []
    flash_env = 0.0
    in_clap   = False
    last_clap = 0.0
    prev_dist = None

    # ── 녹화 상태 ─────────────────────────────────────────────────────────────
    writer    = None
    recording = False

    print("[vfx_bigbang] 실행 중... 두 손을 모았다가 벌리세요.")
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
            dist = float(np.hypot(rc[0]-lc[0], rc[1]-lc[1]))

            if prev_dist is not None:
                if dist < CLAP_DIST:
                    in_clap = True
                if in_clap and dist > CLAP_DIST * CLAP_RATIO:
                    if (now - last_clap) > CLAP_COOLDOWN:
                        cx = int(((lc[0]+rc[0])/2) * fw)
                        cy = int(((lc[1]+rc[1])/2) * fh)
                        spawn_bigbang(particles, img_pool, cx, cy)
                        flash_env = 1.0
                        last_clap = now
                        print(f"  CLAP!  입자={len(particles)}")
                    in_clap = False
            prev_dist = dist
        else:
            prev_dist = None

        # ── 감쇠 ─────────────────────────────────────────────────────────────
        flash_env = max(flash_env * 0.80, 0.0)
        if flash_env < 0.005:
            flash_env = 0.0

        # ── 렌더링 ───────────────────────────────────────────────────────────
        output = frame.copy()

        if L_lms and R_lms:

            # 타원 마스크 생성
            lc  = palm_xy(L_lms)
            rc  = palm_xy(R_lms)
            mask = build_ellipse_mask(lc, rc, fw, fh)

            # ① 타원 안 = 완전 검정 (불투명도 100%)
            output[mask > 0] = 0

            # ② 박수 섬광 (타원 안에만 순간 밝아짐)
            if flash_env > 0.01:
                bright = int(flash_env * 160)
                output[mask > 0] = np.clip(
                    output[mask > 0].astype(np.int32) + bright, 0, 255
                ).astype(np.uint8)

            # ③ 배경 별 생성 (타원 중심 기준)
            cx_f   = int(((lc[0]+rc[0])/2) * fw)
            cy_f   = int(((lc[1]+rc[1])/2) * fh)
            radius = int(np.hypot(rc[0]-lc[0], rc[1]-lc[1]) * fw * 0.45)
            spawn_stars(particles, img_pool, cx_f, cy_f, max(radius, 20))

            # ④ 파티클 업데이트 & 렌더 (마스크 안쪽만)
            alive = []
            for p in particles:
                p.update()
                if p.alive:
                    px2, py2 = int(p.x), int(p.y)
                    in_bounds = 0 <= px2 < fw and 0 <= py2 < fh
                    if in_bounds and mask[py2, px2] > 0:
                        p.draw(output)
                        alive.append(p)
                    elif in_bounds:
                        # 셀 밖으로 나가면 속도 반전 (튕기기)
                        p.vx *= -0.5
                        p.vy *= -0.5
                        alive.append(p)
                    # 화면 밖은 제거
            particles[:] = alive

            # 랜드마크 표시 없음

        # ── 녹화 프레임 저장 ──────────────────────────────────────────────────
        if recording and writer is not None:
            writer.write(output)

        # ── HUD ──────────────────────────────────────────────────────────────
        if recording:
            # 빨간 점 + REC 표시
            cv2.circle(output, (18, 18), 7, (0, 0, 220), -1)
            cv2.putText(output, "REC", (30, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
        else:
            cv2.putText(output, "r:rec  q:quit",
                        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 70, 70), 1)

        cv2.imshow("Big Bang VFX", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            if not recording:
                # 녹화 시작
                save_path = os.path.join(
                    os.path.expanduser("~"), "Downloads",
                    f"rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                )
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(save_path, fourcc, 30, (fw, fh))
                recording = True
                print(f"  [녹화 시작] {save_path}")
            else:
                # 녹화 중지
                recording = False
                writer.release()
                writer = None
                print("  [녹화 중지] 파일 저장 완료")

    if recording and writer is not None:
        writer.release()
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("[vfx_bigbang] 종료")


if __name__ == "__main__":
    main()
