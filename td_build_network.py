"""
TouchDesigner 자동 네트워크 빌더
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
실행 방법:
  1. TouchDesigner 열기
  2. 상단 메뉴 → Dialogs → Textport and DATs → Textport
  3. 아래 코드 전체를 복사해서 Textport에 붙여넣기 → Enter
  4. '/project1' 안에 전체 네트워크가 자동 생성됨
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# ── 설정 ────────────────────────────────────────────────────────────────────
CONTAINER = op('/project1')   # 노드를 생성할 컨테이너 경로
OSC_PORT  = 9000
CAM_INDEX = 0                 # 웹캠 번호 (0 = 기본 카메라)
RES_W, RES_H = 1280, 720
# ─────────────────────────────────────────────────────────────────────────────


def rebuild():
    # ── 기존 노드 삭제 (재실행 시 덮어쓰기) ─────────────────────────────────
    old_names = [
        'oscin_hands', 'sel_hands', 'sel_clap', 'trig_clap',
        'webcam_in', 'feedback_delay', 'xform_trail', 'level_trail',
        'comp_main', 'null_out',
    ]
    for name in old_names:
        existing = CONTAINER.op(name)
        if existing:
            existing.destroy()

    # ── 헬퍼 ─────────────────────────────────────────────────────────────────
    def make(type_str, name, x=0, y=0):
        n = CONTAINER.create(type_str, name)
        n.nodeX = x
        n.nodeY = y
        return n

    def expr(par, expression):
        par.expr = expression
        par.mode = ParMode.EXPRESSION

    # ─────────────────────────────────────────────────────────────────────────
    # CHOP 레이어
    # ─────────────────────────────────────────────────────────────────────────

    # 1. OSC In CHOP — Python에서 OSC 수신
    osc = make('oscin', 'oscin_hands', -1000, 400)
    osc.par.port   = OSC_PORT
    osc.par.active = True
    print(f"  ✓ oscin_hands  (port {OSC_PORT})")

    # 2. Select CHOP — 필요한 채널만 골라서 이름 단축
    sel = make('select', 'sel_hands', -750, 400)
    sel.par.channames = (
        '/hand/left/x /hand/left/y '
        '/hand/right/x /hand/right/y '
        '/hand/distance /hand/spread /hand/velocity'
    )
    sel.par.renameto = 'lx ly rx ry dist spread vel'
    sel.inputConnectors[0].connect(osc)
    print("  ✓ sel_hands")

    # 3. Select CHOP (clap 채널 분리)
    sel_c = make('select', 'sel_clap', -750, 250)
    sel_c.par.channames = '/hand/clap'
    sel_c.par.renameto  = 'clap'
    sel_c.inputConnectors[0].connect(osc)
    print("  ✓ sel_clap")

    # 4. Trigger CHOP — 박수 펄스를 부드러운 엔벨로프로 변환
    trig = make('trigger', 'trig_clap', -500, 250)
    trig.par.attack  = 0.05
    trig.par.decay   = 0.10
    trig.par.sustain = 0.0
    trig.par.release = 0.8
    trig.inputConnectors[0].connect(sel_c)
    print("  ✓ trig_clap  (A:0.05s R:0.8s)")

    # ─────────────────────────────────────────────────────────────────────────
    # TOP 레이어
    # ─────────────────────────────────────────────────────────────────────────

    # 5. Video Device In TOP — 웹캠 입력
    cam = make('videodevicein', 'webcam_in', -500, -100)
    cam.par.device = CAM_INDEX
    cam.par.width  = RES_W
    cam.par.height = RES_H
    print(f"  ✓ webcam_in  (device {CAM_INDEX}, {RES_W}×{RES_H})")

    # 6. Feedback TOP — 이전 프레임을 현재로 끌어옴 (피드백 루프 핵심)
    fb = make('feedback', 'feedback_delay', -250, -100)
    # par.top는 null_out 생성 후 맨 아래에서 연결
    print("  ✓ feedback_delay  (target: null_out — will be linked below)")

    # 7. Transform TOP — 에코마다 약간씩 이동/확대/회전 → 부채꼴 적층
    xf = make('transform', 'xform_trail', 0, -100)
    xf.par.resolutionw = RES_W
    xf.par.resolutionh = RES_H
    #  손 간격이 넓을수록 에코가 바깥으로 퍼짐 (4% 확대)
    expr(xf.par.sx,  "op('sel_hands')['spread'] * 0.04 + 1.0")
    expr(xf.par.sy,  "op('sel_hands')['spread'] * 0.04 + 1.0")
    #  왼손/오른손 위치 차이로 트레일 방향 결정
    expr(xf.par.tx,  "(op('sel_hands')['rx'] - op('sel_hands')['lx']) * 0.005")
    expr(xf.par.ty,  "(op('sel_hands')['ry'] - op('sel_hands')['ly']) * -0.005")
    #  빠르게 벌릴수록 트레일에 회전 추가
    expr(xf.par.rz,  "op('sel_hands')['vel'] * 0.5")
    xf.inputConnectors[0].connect(fb)
    print("  ✓ xform_trail  (scale/translate/rotate ← CHOP expressions)")

    # 8. Level TOP — 트레일 밝기/불투명도 조절
    #    박수 전: 거의 안 보임 / 박수 후: 선명하게 나타났다가 서서히 사라짐
    lv = make('level', 'level_trail', 250, -100)
    expr(lv.par.opacity,    "op('sel_hands')['spread'] * op('trig_clap')[0]")
    lv.par.brightness.val = 0.96   # 에코마다 4% 어두워짐 → 자연스러운 소멸
    lv.inputConnectors[0].connect(xf)
    print("  ✓ level_trail  (opacity ← spread × clap_env)")

    # 9. Composite TOP — 라이브 웹캠 위에 트레일 합성
    cp = make('composite', 'comp_main', 500, -100)
    cp.par.resolutionw = RES_W
    cp.par.resolutionh = RES_H
    cp.par.operand     = 'over'    # 'add' 로 바꾸면 발광 효과
    cp.inputConnectors[0].connect(cam)   # 레이어 0: 라이브 카메라
    cp.inputConnectors[1].connect(lv)    # 레이어 1: 트레일
    print("  ✓ comp_main  (webcam_in over level_trail)")

    # 10. Null TOP — 최종 출력 (뷰어로 열 노드)
    no = make('null', 'null_out', 750, -100)
    no.inputConnectors[0].connect(cp)
    print("  ✓ null_out  (← 이 노드를 뷰어로 열기)")

    # ── 피드백 루프 완성 ─────────────────────────────────────────────────────
    # feedback_delay가 null_out의 '이전 프레임'을 읽어서 루프를 닫음
    fb.par.top = 'null_out'
    print("  ✓ 피드백 루프 연결: feedback_delay.par.top = 'null_out'")

    # ── 완료 ─────────────────────────────────────────────────────────────────
    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  네트워크 빌드 완료!")
    print("  다음 단계:")
    print("  1. null_out 노드를 더블클릭 → 뷰어로 열기")
    print("  2. Python 스크립트 실행: hand_tracker_osc.py")
    print("  3. 웹캠 앞에서 두 손을 모았다가 벌리기")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


# ── 실행 ─────────────────────────────────────────────────────────────────────
print("\n[td_build_network] 노드 생성 시작...")
rebuild()
