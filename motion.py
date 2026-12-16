# =====================================================================
# motion.py : 팔 이동·그리퍼·키보드 조종·물체 재기 (calibrate.py, collect.py 가 같이 씀)
#   ⚠️ 서보 통신은 전부 메인 스레드에서만 (웹 화면 스레드는 arm.last 만 읽음)
#   그리퍼 값들은 이전 auto.py (so101_depth/auto.py) 와 같음
# =====================================================================
import select
import sys
import termios
import time
import tty

import cv2
import numpy as np

import auto as A
import geometry as G

# ----- 그리퍼 (so101_depth/auto.py 와 같은 값) -----
GRIP_SPEED = 1500                # 그리퍼 벌리기·닫기 속도
GRIP_TORQUE = 500                # 쥘 때 그리퍼 토크 제한 (물체에 닿으면 멈추게 낮춤)
GRIP_CLOSE_MAX = 5.0             # 그리퍼가 멈출 때까지 기다리는 최대 시간 (초) — 멈추면 바로 끝남 (예전 2.5초는 느리게 닫힐 때 모자람)
GRIP_EMPTY = 4.0                 # 닫은 뒤 그리퍼가 이 각도(°)보다 작으면 빈손
                                 #   실측 (2026-12-14, 407번) : 빈손 = 끝까지 닫혀 1.1~2.1° / 잡음 cls0 8.3~14.6°, cls1 9.8~12.3°
                                 #   예전 8° 는 cls1 을 6.7° 에서 쥐었을 때 빈손으로 판정 → 4° 로 낮춤
GRIP_MIN_CLOSE = 8.0             # 벌린 각도에서 이만큼(°)도 안 닫혔으면 못 잡음
GRIP_SQUEEZE = 4.0               # 물체에 닿은 위치보다 이만큼(°) 더 닫으라고 명령 → 쥐는 힘
DROP_MARGIN = 1.5                # 들어 올린 뒤 그리퍼가 쥐는 목표값에 이 각도(°) 안으로 닫혀 있으면 놓친 것

# ----- 이동 -----
TELEOP_SPEED = 800               # 키보드 조종 속도 (가장 많이 움직이는 관절, 약 70°/s)
SLOW_SPEED = 500                 # 물체 가까이에서 수직으로 내려가기·올라가기
EXACT_TOL = 0.5                  # move_exact : 관절 오차가 이 각도(°) 안이면 끝
EXACT_MAX_FIX = 4.0              # move_exact : 한 번에 보정하는 최대 각도 (°)
SAFE_CLEAR = 30.0                # 경로 검사 : 그리퍼 끝이 물체 윗면보다 이만큼(mm) 위로 지나가야 함

SHORT = A.SHORT


def fmt(j, names=None):
    return " ".join(f"{SHORT.get(n, n)} {j[n]:+.1f}" for n in (names or j))


# ---------------- 키보드 ----------------
class Keys:
    """터미널에서 Enter 없이 한 글자씩 읽기 (화살표 키는 쓰지 말 것 : Esc 로 읽힘)"""

    def __enter__(self):
        self.old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)

    def get(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
        return None

    def flush(self):
        while self.get() is not None:                       # 누르고 있던 키 반복 입력 버리기
            pass

    def wait(self, allowed, arm=None, monitor=None, state=None):
        """allowed 중 하나가 눌릴 때까지 기다림 (그동안 관절을 읽어서 웹 화면에 보이게)"""
        if monitor is not None and state is not None:
            monitor.state = state
        self.flush()
        while True:
            k = self.get()
            if k is not None and k in allowed:
                return k
            if arm is not None:
                arm.read_deg()
            time.sleep(0.05)


# ---------------- 읽기·기다리기 ----------------
def read_avg(arm, n=5):
    """관절 값을 n번 읽어서 평균 → 관절 이름 → 각도.  한 번도 못 읽으면 None"""
    vals = []
    for _ in range(n * 2):
        r = arm.read_deg()
        if r is not None:
            vals.append([r[k] for k in arm.names])
        if len(vals) >= n:
            break
        time.sleep(0.02)
    return None if not vals else dict(zip(arm.names, np.mean(vals, axis=0).tolist()))


def wait_still(arm, timeout=3.0, min_sec=0.4, n_still=8):
    """팔이 완전히 멈출 때까지 기다림 (0.15° 안 움직임이 n_still 번 연속, 약 0.03초 간격) → 멈췄으면 True"""
    t0, prev, still = time.time(), None, 0
    while time.time() - t0 < timeout:
        now = arm.read_deg()
        if now is not None:
            still = still + 1 if prev and all(abs(now[n] - prev[n]) < 0.15 for n in arm.names) else 0
            if still >= n_still and time.time() - t0 > min_sec:
                return True
            prev = now
        time.sleep(0.03)
    return False


# ---------------- 이동 ----------------
def move(arm, goal, speed=A.SPEED, min_speed=A.MIN_SPEED, timeout=6.0):
    """목표 자세로 (모든 관절이 같이 출발해서 같이 도착) → 도착 여부"""
    arm.goal = dict(goal)
    arm.write_smooth(speed, min_speed)
    return arm.wait(timeout=timeout)


def move_exact(arm, target, speed=A.SPEED, iters=2, names=G.MOVE_JOINTS + ("wrist_roll",)):
    """target 으로 간 뒤, 실제로 읽은 각도가 target 과 다르면 (팔이 처짐) 그 차이만큼 명령을 더 보내서 맞춤
    → (마지막으로 보낸 명령, 실제로 읽은 값)"""
    cmd = dict(target)
    move(arm, cmd, speed)
    for _ in range(iters):
        wait_still(arm, timeout=2.0, min_sec=0.3)
        now = read_avg(arm)
        if now is None:
            break
        err = {n: target[n] - now[n] for n in names}
        if max(abs(e) for e in err.values()) < EXACT_TOL:
            break
        for n in names:
            cmd[n] += float(np.clip(err[n], -EXACT_MAX_FIX, EXACT_MAX_FIX))
        move(arm, cmd, SLOW_SPEED)
    wait_still(arm, timeout=2.0, min_sec=0.3)
    return dict(arm.goal), read_avg(arm)


def raise_tip(arm, kin, mm, speed=SLOW_SPEED):
    """그리퍼 기울기는 그대로 두고 끝을 mm 만큼 위로 (닿을 수 없으면 10mm씩 갈 수 있는 만큼) → 올라간 높이"""
    cur = dict(arm.goal)
    p = kin.tip(cur)
    for up in np.arange(mm, 0.0, -10.0):
        j = kin.ik(p + [0.0, 0.0, up], A.pitch_of(cur), cur)
        if j is not None and G.in_limits(arm, j):
            move(arm, j, speed)
            return float(up)
    return 0.0


def safe_move(arm, kin, goal, min_z, speed=A.SPEED, timeout=6.0):
    """goal 로 가는 길에 그리퍼 끝이 min_z 아래로 처지지 않게 감 → 갔으면 True
    1) 그냥 가도 되면 바로  2) 안 되면 지금 자리에서 먼저 위로  3) 그래도 안 되면 goal 바로 위를 거쳐서 수직으로"""
    if G.lowest_tip_z(kin, arm.goal, goal) >= min_z:
        return move(arm, goal, speed, timeout=timeout)
    cur_z = kin.tip(arm.goal)[2]
    if cur_z < min_z + 40.0:
        raise_tip(arm, kin, min_z + 40.0 - cur_z)
    if G.lowest_tip_z(kin, arm.goal, goal) >= min_z:
        return move(arm, goal, speed, timeout=timeout)
    gp = kin.tip(goal)
    for z in np.arange(max(min_z + 40.0, gp[2]), max(min_z, gp[2]) - 0.1, -10.0):   # goal 바로 위, 닿는 가장 높은 곳
        hi = kin.ik([gp[0], gp[1], z], A.pitch_of(goal), goal)
        if hi is not None and G.in_limits(arm, hi) and G.lowest_tip_z(kin, arm.goal, hi) >= min_z:
            move(arm, hi, speed)
            return move(arm, goal, SLOW_SPEED, timeout=timeout)
    print(f"  ⚠️ 안전한 경로를 못 찾음 (그리퍼 끝이 {min_z:.0f}mm 위로 못 지나감)")
    return False


def go_home_safe(arm, kin, home, up_mm=40.0):
    """물체 근처에서 초기 자세로 : 먼저 그리퍼 끝을 위로 올린 뒤"""
    raise_tip(arm, kin, up_mm)
    A.go_home(arm, home)


# ---------------- 그리퍼 ----------------
def set_speed(arm, name, value, tries=3):
    """관절 하나의 속도 — 써 넣은 뒤 다시 읽어서 확인 (가끔 안 들어감 → 키보드 조종 뒤 그리퍼가 최저 속도 70 으로 남아 아주 느리게 닫혔음)
    → 들어갔으면 True"""
    i = arm.calib[name]["id"]
    for _ in range(tries):
        arm.packet.write2ByteTxRx(arm.port, i, A.ADDR_GOAL_VELOCITY, int(value))
        got, comm, _ = arm.packet.read2ByteTxRx(arm.port, i, A.ADDR_GOAL_VELOCITY)
        if comm == A.scs.COMM_SUCCESS and got == int(value):
            return True
    print(f"  ⚠️ {name} 속도 {int(value)} 가 안 들어감")
    return False


def set_grip_torque(arm, value):                            # 그리퍼만 토크 제한
    arm.packet.write2ByteTxRx(arm.port, arm.calib["gripper"]["id"], A.ADDR_TORQUE_LIMIT, int(value))


def set_gripper(arm, deg, wait=0.6):
    set_speed(arm, "gripper", GRIP_SPEED)
    arm.goal["gripper"] = deg
    arm.write()
    time.sleep(wait)


def wait_gripper(arm, start):
    """닫으라고 보낸 뒤 그리퍼가 멈출 때까지 기다림 (약 0.2초 안 움직이면 끝, 최대 GRIP_CLOSE_MAX).  start = 닫기 전 각도
    → 멈췄으면 True, 시간이 다 돼도 움직이고 있었으면 False"""
    t0, prev, still, resent = time.time(), None, 0, False
    while time.time() - t0 < GRIP_CLOSE_MAX:
        now = arm.read_deg()
        t = time.time() - t0
        if now is not None:
            g = now["gripper"]
            still = still + 1 if prev is not None and abs(g - prev) < 0.15 else 0
            if still >= 6 and t > 0.3:                      # 약 0.2초 안 움직임 → 물체에 닿았거나 다 닫힘
                return True
            if not resent and t > 0.3 and start - g < 8.0 and still == 0:   # 너무 느리면 속도·목표 다시 보냄
                set_speed(arm, "gripper", GRIP_SPEED)
                arm.write()
                resent = True
            prev = g
        time.sleep(0.03)
    print(f"  ⚠️ 그리퍼가 {GRIP_CLOSE_MAX:.0f}초 안에 멈추지 않음 (아직 닫히는 중일 수 있음)")
    return False


def close_gripper(arm):
    """그리퍼를 토크를 낮춰서 닫음 → (잡았는지, 멈춘 각도, 쥐고 있을 목표값)"""
    open_deg = arm.goal["gripper"]
    set_grip_torque(arm, GRIP_TORQUE)                       # 물체에 닿으면 멈추게
    set_speed(arm, "gripper", GRIP_SPEED)
    arm.goal["gripper"] = arm.limits("gripper")[0]          # 끝까지 닫으라고 명령
    arm.write()
    wait_gripper(arm, open_deg)
    now = read_avg(arm, n=3)
    grip_at = now["gripper"] if now else arm.goal["gripper"]
    held = GRIP_EMPTY < grip_at < open_deg - GRIP_MIN_CLOSE
    grip_hold = max(arm.limits("gripper")[0], grip_at - GRIP_SQUEEZE) if held else open_deg
    arm.goal["gripper"] = grip_hold                         # 닿은 위치보다 조금만 더 닫은 값으로 유지
    arm.write()
    return held, grip_at, grip_hold


def release_gripper(arm, open_deg, wait=0.6):
    set_gripper(arm, open_deg, wait)
    set_grip_torque(arm, A.ARM_TORQUE)                      # 그리퍼 토크 제한을 원래대로


# ---------------- 물체 재기 ----------------
def measure_target(vision, n=10, near=None, timeout=4.0, min_depth=0.0):
    """비전 결과 n개 동안 같은 물체를 재서 평균
    near = None → 맨 위 물체,  near = (u, v) px → 그 위치에 가장 가까운 물체
    min_depth : 카메라에서 이보다 가까운 검출은 무시 (초기 자세에서 그리퍼 손가락은 약 70~110mm)
    → dict (xyz 카메라 mm 평균, center px, depth, cls, conf, count, 마지막 프레임 color / depth_mm / mask / objects)  또는 None"""
    seq, t0 = vision.latest()[3], time.time()
    xyz, uv, deps, clss, confs, last = [], [], [], [], [], None
    while len(xyz) < n and time.time() - t0 < timeout:
        color, depth_mm, objects, seq = vision.read(seq)
        cand = [o for o in objects if o["xyz"] is not None and o["depth"] >= min_depth]   # 맨 위 물체부터 정렬돼 있음
        if not cand:
            continue
        if near is None:
            o = cand[0]
        else:
            o = min(cand, key=lambda o: np.hypot(o["center"][0] - near[0], o["center"][1] - near[1]))
        if o is None:
            continue
        xyz.append(o["xyz"]); uv.append(o["center"]); deps.append(o["depth"])
        clss.append(o["cls"]); confs.append(o["conf"])
        last = (color, depth_mm, o["mask"], objects)
    if len(xyz) < max(1, n // 2):
        return None
    return {"xyz": np.mean(xyz, axis=0), "center": np.mean(uv, axis=0), "depth": float(np.median(deps)),
            "cls": max(set(clss), key=clss.count), "conf": float(np.mean(confs)), "count": len(xyz),
            "color": last[0].copy(), "depth_mm": last[1].copy(), "mask": last[2].copy(), "objects": last[3],
            "n_valid": len([o for o in last[3] if o["xyz"] is not None and o["depth"] >= min_depth])}


# ---------------- 키보드 조종 (그리퍼 수직) ----------------
class Teleop:
    """그리퍼 기울기를 유지한 채 키보드로 끝 위치·roll·그리퍼를 조금씩 움직임 (IK 로 관절 계산)
      W/S 앞·뒤   A/D 왼쪽·오른쪽   R/F 위·아래   Q/E roll   O/C 그리퍼 벌리기·닫기
      T/G 기울기 (T = 더 수직으로, G = 덜 숙임. 수직 90° 는 높이·멀리 못 감 → 닿지 않으면 G 로 조금 눕힘)
      1/2/3 한 번에 움직이는 크기 (10mm·5° / 2mm·1° / 0.5mm·0.5°)
      시작 기울기 = 지금 자세의 기울기"""
    STEPS = ((10.0, 5.0, 5.0), (2.0, 1.0, 2.0), (0.5, 0.5, 1.0))   # (이동 mm, roll·기울기 °, 그리퍼 °)
    PITCH_RANGE = (55.0, 95.0)                                      # 기울기 허용 범위 (°)
    HELP = "W/S 앞뒤 A/D 좌우 R/F 위아래 Q/E roll T/G 기울기 O/C 그리퍼 1/2/3 크기"

    def __init__(self, arm, kin, monitor=None, z_min=2.0, speed=TELEOP_SPEED):
        self.arm, self.kin, self.monitor = arm, kin, monitor
        self.z_min, self.speed = z_min, speed
        self.level = 1

    def run(self, keys, title, exit_keys="\n\x1b"):
        """exit_keys 중 하나가 눌리면 끝 → 그 키 ('\\n' = Enter, '\\x1b' = Esc)"""
        arm, kin = self.arm, self.kin
        j = dict(arm.goal)
        xyz = kin.tip(j)
        pitch = A.pitch_of(j)
        print(f"🎮 {title} | {self.HELP} | Enter 확정 / Esc 취소")
        keys.flush()
        t_read = 0.0
        while True:
            if time.time() - t_read > 0.1:                  # 웹 화면에 관절 값이 보이게
                arm.read_deg()
                t_read = time.time()
            k = keys.get()
            if k is None:
                time.sleep(0.01)
                continue
            if k in exit_keys:
                print()
                return k
            if k in "123":
                self.level = int(k) - 1
            d, dr, dg = self.STEPS[self.level]
            er, el = kin._dirs(j["shoulder_pan"])
            move = {"w": d * er, "s": -d * er, "a": d * el, "d": -d * el,
                    "r": np.array([0, 0, d]), "f": np.array([0, 0, -d])}.get(k)
            new_xyz, ref, new_pitch = xyz.copy(), dict(j), pitch
            if move is not None:
                new_xyz = xyz + move
            elif k in "tg":
                new_pitch = float(np.clip(pitch + (dr if k == "t" else -dr), *self.PITCH_RANGE))
            elif k in "qe":
                ref["wrist_roll"] += dr if k == "q" else -dr
            elif k in "oc":
                ref["gripper"] += dg if k == "o" else -dg
            elif k not in "123":
                continue
            msg = ""
            if new_xyz[2] < self.z_min:
                msg = f"바닥 {self.z_min:.0f}mm 아래로는 안 내려감"
            else:
                sol = kin.ik(new_xyz, new_pitch, ref)
                if sol is None or not G.in_limits(arm, sol):
                    msg = "닿을 수 없음 (관절 범위 끝" + (", G 로 조금 눕혀 볼 것)" if pitch > 80 else ")")
                else:
                    j, xyz, pitch = sol, new_xyz, new_pitch
                    arm.goal = dict(j)
                    arm.write_smooth(self.speed, A.MIN_SPEED)
            status = (f"[{self.STEPS[self.level][0]:g}mm] x {xyz[0]:6.1f} y {xyz[1]:6.1f} z {xyz[2]:6.1f}"
                      f" | pitch {pitch:4.1f} roll {j['wrist_roll']:+6.1f} grip {j['gripper']:5.1f}")
            if self.monitor is not None:
                self.monitor.state = f"{title} {status}"
            print(f"\r  {status} {('⚠️ ' + msg) if msg else ''}" + " " * 10, end="", flush=True)


# ---------------- roll 방향 재기 ----------------
def _rotation(p0, p1, min_n=8):
    """특징점 짝 → 화면 회전 각도 (°, + = 가로축이 아래쪽으로 돎) 와 맞은 수.  모자라면 (None, 0)"""
    if len(p0) < min_n:
        return None, 0
    Mx, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if Mx is None:
        return None, 0
    return float(np.degrees(np.arctan2(Mx[1, 0], Mx[0, 0]))), int(inl.sum())


def _mask_angle(objects):
    """top 물체 마스크의 긴 축 각도 (°, 화면 가로축에서 아래쪽으로 +).  없으면 None"""
    o = next((o for o in objects if o["top"]), None)
    if o is None:
        return None
    m = cv2.moments(o["mask"].astype(np.uint8), binaryImage=True)
    if m["m00"] < 200:
        return None
    return float(np.degrees(0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])))


def measure_roll_sign(arm, vision, delta=20.0, save_dir=None):
    """지금 자세 (초기 자세) 에서 wrist_roll 을 +delta° 돌렸다가 돌아옴 → 화면에서 무엇이 어느 쪽으로 도는지
      1) 먼 배경 (150mm 밖) ORB 특징점이 돌거나  2) top 물체 마스크 (긴 축) 가 돌면 → 카메라가 roll 과 같이 돎
         : 장면은 반대로 돌아 보임 → 회전 < 0 이면 roll + = 오른손 회전 (바닥이 민무늬라 특징점이 적으면 2) 로 판단)
      3) 가까운 손가락 (130mm 안) 이 돌면 → 카메라는 손목에 고정 : 손가락이 실제로 도는 방향 그대로 → 회전 > 0 이면 오른손 회전
    → (roll_sign 또는 None, 진단 dict)"""
    def grab():
        wait_still(arm, timeout=2.0, min_sec=0.3)
        time.sleep(0.3)
        seq = vision.latest()[3]
        color, depth, objects, _ = vision.read(seq)
        return color.copy(), depth.copy(), _mask_angle(objects), read_avg(arm, n=3)

    base = dict(arm.goal)
    c0, d0, m0, j0 = grab()
    turned = dict(base)
    turned["wrist_roll"] += delta
    move(arm, turned, SLOW_SPEED)
    c1, d1, m1, j1 = grab()
    move(arm, base, SLOW_SPEED)
    wait_still(arm, timeout=2.0)
    moved = (j1["wrist_roll"] - j0["wrist_roll"]) if j0 and j1 else 0.0
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / "roll_check_0.jpg"), c0)
        cv2.imwrite(str(save_dir / "roll_check_1.jpg"), c1)
    info = {"roll_moved_deg": round(float(moved), 2)}
    if abs(moved) < delta * 0.5:
        info["why"] = "wrist_roll 이 거의 안 움직임"
        return None, info

    g0, g1 = cv2.cvtColor(c0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(4000)
    k0, e0 = orb.detectAndCompute(g0, None)
    k1, e1 = orb.detectAndCompute(g1, None)
    if e0 is None or e1 is None:
        info["why"] = "특징점 없음"
        return None, info
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(e0, e1)
    p0 = np.float32([k0[m.queryIdx].pt for m in matches])
    p1 = np.float32([k1[m.trainIdx].pt for m in matches])
    z = np.array([d0[min(int(v), d0.shape[0] - 1), min(int(u), d0.shape[1] - 1)] for u, v in p0]) if len(p0) else np.zeros(0)
    near = (z > 0) & (z < 130.0)                            # 그리퍼 손가락
    far = z > 150.0                                         # 바닥·상자
    a_far, n_far = _rotation(p0[far], p1[far])
    a_near, n_near = _rotation(p0[near], p1[near])
    a_mask = None if m0 is None or m1 is None else float(G.wrap90(m1 - m0))
    info.update(far_rot_deg=None if a_far is None else round(a_far, 2), far_inliers=n_far,
                near_rot_deg=None if a_near is None else round(a_near, 2), near_inliers=n_near, matches=len(matches),
                mask_rot_deg=None if a_mask is None else round(a_mask, 2))
    sgn = float(np.sign(moved))
    if a_far is not None and n_far >= 15 and abs(a_far) >= 2.0:
        info["camera"] = "rotates_with_roll (background)"
        return int(-np.sign(a_far) * sgn), info
    if a_mask is not None and abs(a_mask) >= 3.0:
        info["camera"] = "rotates_with_roll (object mask)"
        return int(-np.sign(a_mask) * sgn), info
    if a_near is not None and abs(a_near) >= 2.0:
        info["camera"] = "fixed_on_wrist"
        return int(np.sign(a_near) * sgn), info
    info["why"] = "배경도 손가락도 거의 안 돎"
    return None, info


# ---------------- 서보 온도 · 쉬는 자세 ----------------
ADDR_PRESENT_TEMP = 63           # 서보 현재 온도 (°C, 1 byte)
REST_POSE = {"shoulder_lift": -103.0, "elbow_flex": 87.0, "wrist_flex": 65.0}   # 팔을 접어 받침에 얹는 자세 (처음 켰을 때 자세 근처)


def read_temps(arm):
    """관절 이름 → 온도 (°C).  못 읽은 관절은 빠짐"""
    out = {}
    for n in arm.names:
        v, comm, _ = arm.packet.read1ByteTxRx(arm.port, arm.calib[n]["id"], ADDR_PRESENT_TEMP)
        if comm == A.scs.COMM_SUCCESS:
            out[n] = int(v)
    return out


def torque_off(arm):
    for n in arm.names:
        arm.packet.write1ByteTxRx(arm.port, arm.calib[n]["id"], A.ADDR_TORQUE_ENABLE, 0)


def park(arm, kin, home):
    """사람 없이 끝날 때 : 초기 자세 → 접힌 자세 → 도착했으면 토크 끔 (서보가 계속 힘을 주며 뜨거워지지 않게)
    → 토크를 껐으면 True"""
    raise_tip(arm, kin, 30.0)
    A.go_home(arm, home)
    rest = dict(home)
    rest.update(REST_POSE)
    move(arm, rest, SLOW_SPEED, timeout=8.0)
    wait_still(arm, timeout=3.0)
    now = read_avg(arm)
    err = max(abs(now[n] - arm.clamped(n)) for n in REST_POSE) if now else 99.0
    if err > 10.0:
        print(f"⚠️ 접힌 자세에 못 감 (오차 {err:.0f}°) → 토크를 끄지 않고 그 자리에 멈춤")
        arm.hold()
        return False
    time.sleep(0.5)
    torque_off(arm)
    return True
