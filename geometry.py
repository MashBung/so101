# =====================================================================
# geometry.py : SO-101 팔 기하 계산 (FK / IK) + D405 카메라 ↔ 로봇 좌표
#   로봇 좌표 (mm) : 원점 = pan 축이 책상과 만나는 점, z = 위.  x·y 방향은 pan 0° 기준 (보정에서 회전까지 같이 맞춤)
#   카메라 좌표 (mm) : D405 color 기준 오른쪽 X, 아래 Y, 앞 Z
#   보정 파일 : calibration/cam_to_base.json (calibrate.py 가 만듦)
#   ⚠️ 여기는 계산만 함 (서보·카메라에 직접 접근하지 않음)
# =====================================================================
import json
import time

import numpy as np

import auto as A

CALIB_FILE = A.CALIB_DIR / "cam_to_base.json"      # 카메라 → 로봇 보정 결과
POINTS_FILE = A.CALIB_DIR / "calib_points.json"    # 보정 때 찍은 점들 (다시 맞출 때 씀)
VERTICAL = 90.0                                     # 그리퍼 기울기 (lift+elbow+flex) 90° = 바로 아래 (+ 가 숙이는 방향)
MOVE_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
PAN_OFFSET_RANGE = (-40.0, 60.0)                    # 보정 때 찾아볼 shoulder 축 앞쪽 거리 범위 (mm)

_LA, _LB = np.hypot(*A.UPPER), np.hypot(*A.LOWER)                                   # 두 링크 길이
_AU, _AL = np.arctan2(A.UPPER[1], A.UPPER[0]), np.arctan2(A.LOWER[1], A.LOWER[0])   # 0° 자세에서 링크 방향


def wrap_rad(rad):                   # 각도를 -π ~ π 로
    return (rad + np.pi) % (2 * np.pi) - np.pi


def solve_lift_elbow(target, elbow_ref):
    """wrist 위치 target (r, z : shoulder_lift 축 기준 mm) → (lift°, elbow°).  코사인 법칙 (so101_conformer/auto.py.nojacobian 과 같음)
    팔 모양(팔꿈치 위/아래)은 elbow_ref 와 가까운 쪽.  닿지 않으면 None"""
    c = (target @ target - _LA * _LA - _LB * _LB) / (2 * _LA * _LB)   # 두 링크 사이 각도의 cos
    if abs(c) > 1.0:
        return None
    best = None
    for phi in (np.arccos(c), -np.arccos(c)):
        q2 = wrap_rad(_AL - _AU - phi)
        v = _LA * np.array([np.cos(_AU), np.sin(_AU)]) + _LB * np.array([np.cos(_AL - q2), np.sin(_AL - q2)])
        q1 = wrap_rad(np.arctan2(v[1], v[0]) - np.arctan2(target[1], target[0]))
        lift, elbow = np.degrees(q1), np.degrees(q2)
        if best is None or abs(elbow - elbow_ref) < abs(best[1] - elbow_ref):
            best = (lift, elbow)
    return best


# ---------------- 1) FK / IK ----------------
class Kinematics:
    """pan_sign   : pan 각도 + 가 로봇 좌표에서 어느 쪽으로 도는지 (+1 / -1)
       pan_offset : shoulder_lift 축이 pan 축보다 앞에 있는 거리 (mm)
       → 둘 다 보정 (calibrate.py) 에서 찾음. 보정 전에는 +1, 0 으로 써도 키보드 조종은 됨 (방향만 다를 수 있음)"""

    def __init__(self, pan_sign=1.0, pan_offset=0.0):
        self.pan_sign, self.pan_offset = float(pan_sign), float(pan_offset)

    def planar(self, j):
        """팔을 옆에서 본 그리퍼 끝 (pan 축에서 앞 r, 책상에서 위 z) mm"""
        w = A.wrist_pos(j["shoulder_lift"], j["elbow_flex"])
        t = w + A._rot(np.radians(A.pitch_of(j)), A.GRIPPER)
        return self.pan_offset + t[0], A.SHOULDER_Z + t[1]

    def _dirs(self, pan_deg):
        a = np.radians(self.pan_sign * pan_deg)
        er = np.array([np.cos(a), np.sin(a), 0.0])          # 팔이 뻗은 방향 (앞)
        el = np.array([-np.sin(a), np.cos(a), 0.0])         # 팔 기준 왼쪽
        return er, el

    def tip(self, j):
        """관절 → 그리퍼 끝 (x, y, z) mm"""
        r, z = self.planar(j)
        er, _ = self._dirs(j["shoulder_pan"])
        return r * er + np.array([0.0, 0.0, z])

    def frame(self, j):
        """관절 → 그리퍼 좌표계 (R 3x3, t 3) : 열 = [그리퍼가 향하는 방향, 왼쪽, 그리퍼 '위'], 원점 = 그리퍼 끝
        (roll 은 넣지 않음 → 카메라 계산은 roll 을 초기 자세 값 그대로 둔 자세에서만 씀)"""
        er, el = self._dirs(j["shoulder_pan"])
        ez = np.array([0.0, 0.0, 1.0])
        p = np.radians(A.pitch_of(j))
        g = A._rot(p, np.array([1.0, 0.0]))                 # 그리퍼 방향 (앞 r, 위 z)
        u = A._rot(p, np.array([0.0, 1.0]))
        R = np.column_stack([g[0] * er + g[1] * ez, el, u[0] * er + u[1] * ez])
        return R, self.tip(j)

    def ik(self, xyz, pitch_deg, ref):
        """그리퍼 끝을 xyz (mm) 에, 그리퍼 기울기 pitch_deg 로 → 관절 dict (roll·gripper 는 ref 그대로).  못 가면 None
        (관절 범위 검사는 in_limits 로 따로)"""
        x, y, z = (float(v) for v in xyz)
        pan = self.pan_sign * np.degrees(np.arctan2(y, x))
        pan += 360.0 * np.round((ref["shoulder_pan"] - pan) / 360.0)   # ref 와 가까운 쪽 (±180° 건너뛰지 않게)
        r = np.hypot(x, y) - self.pan_offset
        if r < 30.0:                                        # pan 축 바로 위 → 계산 불안정
            return None
        w = np.array([r, z - A.SHOULDER_Z]) - A._rot(np.radians(pitch_deg), A.GRIPPER)   # wrist_flex 축이 있어야 할 곳
        le = solve_lift_elbow(w, ref["elbow_flex"])
        if le is None:
            return None
        lift, elbow = le
        out = dict(ref)
        out.update(shoulder_pan=float(pan), shoulder_lift=float(lift), elbow_flex=float(elbow),
                   wrist_flex=float(pitch_deg - lift - elbow))
        return out

    def state(self):
        return {"pan_sign": self.pan_sign, "pan_offset_mm": self.pan_offset}


def in_limits(arm, j, names=None):
    """관절 dict 가 전부 관절 범위 안인지 (names 를 주면 그 관절만)"""
    for n in (names or arm.names):
        lo, hi = arm.limits(n)
        if not lo <= j[n] <= hi:
            return False
    return True


def lerp(a, b, t, names=MOVE_JOINTS):
    out = dict(a)
    for n in names:
        out[n] = a[n] + (b[n] - a[n]) * t
    return out


def lowest_tip_z(kin, a, b, n=30):
    """자세 a → b 로 모든 관절이 같이 움직일 때 지나가는 그리퍼 끝 최저 높이 (mm)"""
    return min(kin.tip(lerp(a, b, t))[2] for t in np.linspace(0.0, 1.0, n))


# ---------------- 2) 카메라 ----------------
def pixel_to_cam(u, v, Z, cam):
    """화면 (u, v) px + 깊이 Z mm → 카메라 좌표 (X, Y, Z) mm.  cam = D405Thread (fx, fy, ppx, ppy)"""
    return np.array([(u - cam.ppx) / cam.fx * Z, (v - cam.ppy) / cam.fy * Z, Z])


def cam_to_pixel(P, cam):
    return np.array([P[0] / P[2] * cam.fx + cam.ppx, P[1] / P[2] * cam.fy + cam.ppy])


class Calibration:
    """카메라가 그리퍼에 붙어 있는 위치 (R_gc, t_gc) + 팔 기하 (Kinematics)
    → 어떤 자세에서든 카메라 좌표 ↔ 로봇 좌표.  (roll 은 초기 자세 값일 때만 맞음)"""

    def __init__(self, kin, R_gc, t_gc, info=None):
        self.kin = kin
        self.R_gc, self.t_gc = np.asarray(R_gc, float), np.asarray(t_gc, float)
        self.info = info or {}

    def cam_pose(self, j):
        """자세 j 에서 카메라 좌표계 (R_bc, t_bc) : 로봇 = R_bc · 카메라 + t_bc"""
        R_bg, t_bg = self.kin.frame(j)
        return R_bg @ self.R_gc, R_bg @ self.t_gc + t_bg

    def cam_to_base(self, P_c, j):
        R, t = self.cam_pose(j)
        return R @ np.asarray(P_c, float) + t

    def base_to_cam(self, P_b, j):
        R, t = self.cam_pose(j)
        return R.T @ (np.asarray(P_b, float) - t)

    def save(self, path=None, extra=None):
        path = path or CALIB_FILE                           # 부를 때 정함 (기본값을 정의할 때 고정하지 않게)
        # 실제 값 (kin, R_gc, t_gc) 을 맨 뒤에 → info 안에 예전 값이 남아 있어도 덮어쓰지 못하게
        d = {**self.info, **(extra or {}), **self.kin.state(), "R_gc": self.R_gc.round(8).tolist(),
             "t_gc": self.t_gc.round(4).tolist(), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, path=None):
        path = path or CALIB_FILE
        if not path.exists():
            return None
        d = json.loads(path.read_text())
        info = {k: v for k, v in d.items() if k not in ("R_gc", "t_gc", "pan_sign", "pan_offset_mm", "saved_at")}
        info["saved_at"] = d.get("saved_at")
        return cls(Kinematics(d["pan_sign"], d["pan_offset_mm"]), d["R_gc"], d["t_gc"], info=info)


# ---------------- 3) 보정 : 카메라 점 ↔ 그리퍼 끝으로 찍은 점 ----------------
def kabsch(P, Q):
    """R·P_i + t ≈ Q_i 가 되는 회전 R, 이동 t (최소제곱, 뒤집기 없음)"""
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def _fit_once(cam_pts, joints, kin):
    Q = np.array([kin.tip(j) for j in joints])
    R, t = kabsch(cam_pts, Q)
    res = np.linalg.norm(cam_pts @ R.T + t - Q, axis=1)
    return R, t, res


def fit_calibration(cam_pts, joints, home_joints, step=0.5):
    """cam_pts  : (N,3) 초기 자세에서 잰 물체 윗면 중심 (카메라 좌표 mm)
       joints   : N 개 관절 dict — 그리퍼 끝으로 그 점을 찍었을 때 (읽은 값)
       home_joints : 카메라로 잴 때의 초기 자세 (읽은 값 평균)
    → pan_sign (±1) × pan_offset (mm) 를 다 해 보고 오차가 가장 작은 것 → dict"""
    cam_pts = np.asarray(cam_pts, float)
    best = None
    for s in (1.0, -1.0):
        for d in np.arange(PAN_OFFSET_RANGE[0], PAN_OFFSET_RANGE[1] + 1e-9, step):
            kin = Kinematics(s, d)
            R, t, res = _fit_once(cam_pts, joints, kin)
            rms = float(np.sqrt(np.mean(res ** 2)))
            if best is None or rms < best["rms"]:
                best = {"kin": kin, "R": R, "t": t, "res": res, "rms": rms}
    kin, R, t = best["kin"], best["R"], best["t"]

    # 하나씩 빼고 맞춘 뒤 뺀 점의 오차 (처음 보는 위치에서 얼마나 맞는지 — 점 수가 적으면 이 값을 볼 것)
    loo = []
    if len(cam_pts) >= 5:
        for i in range(len(cam_pts)):
            keep = [k for k in range(len(cam_pts)) if k != i]
            Ri, ti, _ = _fit_once(cam_pts[keep], [joints[k] for k in keep], kin)
            loo.append(float(np.linalg.norm(Ri @ cam_pts[i] + ti - kin.tip(joints[i]))))

    # 카메라가 그리퍼에 붙어 있는 위치 : 초기 자세의 그리퍼 좌표계 기준
    R_bg, t_bg = kin.frame(home_joints)
    calib = Calibration(kin, R_bg.T @ R, R_bg.T @ (t - t_bg),
                        info={"rms_mm": round(best["rms"], 3), "n_points": len(cam_pts),
                              "residuals_mm": [round(float(r), 2) for r in best["res"]],
                              "loo_mm": [round(r, 2) for r in loo],
                              "R_home": R.round(8).tolist(), "t_home": t.round(4).tolist(),
                              "home_joints": {k: round(float(v), 3) for k, v in home_joints.items()}})
    return calib


# ---------------- 4) 관찰 자세 : 카메라가 물체를 위에서 가까이 보는 자세 ----------------
def solve_view_pose(calib, P_obj, dist, ref, arm=None, offset=(0.0, 0.0), iters=40):
    """카메라 광축이 P_obj (로봇 좌표) 를 지나고 거리 dist mm 가 되는 자세 (offset 을 주면 화면 가운데에서 그만큼 mm 비킴)
    그리퍼 기울기·roll·그리퍼 = ref 그대로 (초기 자세처럼 카메라가 아래를 봄).  풀 변수 = pan, lift, elbow
    → 관절 dict 또는 None (못 풂 / 관절 범위 밖)"""
    pitch = A.pitch_of(ref)
    goal = np.array([offset[0], offset[1], dist], float)

    def joints(q):
        j = dict(ref)
        j.update(shoulder_pan=q[0], shoulder_lift=q[1], elbow_flex=q[2], wrist_flex=pitch - q[1] - q[2])
        return j

    def resid(q):
        return calib.base_to_cam(P_obj, joints(q)) - goal

    q = np.array([ref["shoulder_pan"], ref["shoulder_lift"], ref["elbow_flex"]], float)
    r = resid(q)
    for _ in range(iters):
        if np.linalg.norm(r) < 0.2:
            break
        J = np.column_stack([(resid(q + e) - r) / 0.05 for e in np.eye(3) * 0.05])   # mm / °
        dq = np.linalg.lstsq(J.T @ J + 1e-4 * np.eye(3), -J.T @ r, rcond=None)[0]
        dq *= min(1.0, 10.0 / max(np.abs(dq).max(), 1e-9))   # 한 번에 10° 넘게 안 바꿈
        q = q + dq
        r = resid(q)
    if np.linalg.norm(r) > 1.0:
        return None
    j = joints(q)
    if arm is not None and not in_limits(arm, j, MOVE_JOINTS):
        return None
    return j


# ---------------- 5) 바닥 수평 맞추기 : 점 몇 개로 맞춘 회전은 몇 도 틀어질 수 있음 → depth 바닥 평면으로 기울기만 바로잡음 ----------------
def fit_plane(P, thresh=2.0, iters=300, seed=0):
    """점 (N,3) 에서 가장 큰 평면 (RANSAC) → (법선, 평면 위 점 비율).  법선은 카메라 쪽 (원점 쪽) 을 향하게"""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        inl = np.abs((P - s[0]) @ n) < thresh
        if best is None or inl.sum() > best[1].sum():
            best = (n, inl)
    pts = P[best[1]]
    c = pts.mean(0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][2]   # 평면 위 점들로 다시 맞춤 (3x3 고유값, 메모리 적게)
    if n @ (-c) < 0:                                        # 카메라 쪽 = 위
        n = -n
    return n, float(best[1].mean())


def _rot_between(a, b):
    """단위벡터 a 를 b 로 돌리는 가장 작은 회전"""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def level_calibration(calib, n_cam, joints, points):
    """n_cam : 자세 joints 에서 잰 바닥 법선 (카메라 좌표, 위쪽).  로봇 좌표에서 이게 정확히 위 (0,0,1) 가 되게 회전을 고치고
    이동 (t_gc) 은 points (calibrate.py 의 점들) 로 다시 맞춤 → (새 Calibration, 고친 각도 °)"""
    R_bc, _ = calib.cam_pose(joints)
    v = R_bc @ n_cam
    fix = _rot_between(v / np.linalg.norm(v), np.array([0.0, 0.0, 1.0]))
    R_bg, _ = calib.kin.frame(joints)
    R_gc = R_bg.T @ fix @ R_bc
    ts = []
    for p in points:
        Rh, th = calib.kin.frame(p["home"])
        ts.append(Rh.T @ (calib.kin.tip(p["joints"]) - th) - R_gc @ np.asarray(p["cam"]))
    t_gc = np.mean(ts, axis=0)
    new = Calibration(calib.kin, R_gc, t_gc, info=dict(calib.info))
    res = [float(np.linalg.norm(new.cam_to_base(p["cam"], p["home"]) - calib.kin.tip(p["joints"]))) for p in points]
    angle = float(np.degrees(np.arccos(np.clip(v @ [0, 0, 1] / np.linalg.norm(v), -1, 1))))
    new.info.update(rms_mm=round(float(np.sqrt(np.mean(np.square(res)))), 3), residuals_mm=[round(r, 2) for r in res],
                    rms_before_level_mm=calib.info.get("rms_mm"), level_fix_deg=round(angle, 2))
    return new, angle


# ---------------- 6) 그리퍼가 닫히는 방향 (roll) ----------------
#   가정 : 카메라는 그리퍼 몸통에 붙어서 wrist_roll 과 같이 돎. 초기 자세 roll 에서 손가락이 닫히는 방향 = 카메라 X 축
#          (초기 자세 화면 아래쪽에 두 손가락이 좌우로 나란히 보임)
#   roll_sign : wrist_roll 각도가 + 일 때 그리퍼 방향 축 기준 오른손 회전이면 +1 (motion.measure_roll_sign 으로 잼)
def _closing_dirs(calib, j, rolls):
    """자세 j 에서 roll 값들 (N,) 일 때 닫히는 방향 (3, N) 로봇 좌표"""
    s = calib.info.get("roll_sign")
    if s is None:
        raise RuntimeError("roll 방향을 모름 → self_collect.py 시작할 때 잼 (calibration 에 roll_sign 저장)")
    r0 = calib.info["home_joints"]["wrist_roll"]
    th = np.radians(s * (np.asarray(rolls, float) - r0))
    c = calib.R_gc[:, 0]                                    # 카메라 X 축 (그리퍼 좌표)
    cr = np.stack([np.full_like(th, c[0]), c[1] * np.cos(th) - c[2] * np.sin(th), c[1] * np.sin(th) + c[2] * np.cos(th)])
    R_bg, _ = calib.kin.frame(j)
    return R_bg @ cr


def closing_yaw(calib, j):
    """자세 j (roll 포함) 에서 손가락이 닫히는 방향을 위에서 본 각도 (°, 0~180, 로봇 x 축 기준 반시계)"""
    d = _closing_dirs(calib, j, [j["wrist_roll"]])[:, 0]
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180.0)


def wrap90(deg):
    return (np.asarray(deg) + 90.0) % 180.0 - 90.0


def roll_for_yaw(calib, j, psi, arm=None, step=0.5):
    """자세 j 에서 닫히는 방향이 psi (°) 가 되는 wrist_roll → (roll, 남은 오차 °).  180° 돌린 것도 같은 집기라 둘 중 지금과 가까운 쪽"""
    lo, hi = arm.limits("wrist_roll") if arm is not None else (-179.0, 179.0)
    rolls = np.arange(lo, hi, step)
    d = _closing_dirs(calib, j, rolls)
    yaw = np.degrees(np.arctan2(d[1], d[0]))
    err = np.abs(wrap90(yaw - psi))
    ok = err <= err.min() + 0.5
    k = np.flatnonzero(ok)[np.argmin(np.abs(rolls[ok] - j["wrist_roll"]))]
    return float(rolls[k]), float(err[k])


# ---------------- 7) 부호 있는 닫히는 방향 (0~360°) — 고정 손가락 / 움직이는 손가락 쪽까지 구분 ----------------
#   SO-101 그리퍼는 손가락 하나만 움직여서 실제로 집는 중심이 한쪽으로 치우침 (771번 분석 : 닫히는 방향으로 약 +12mm)
#   → 180° 돌린 자세는 같은 집기가 아님.  dense Q-map (grasp_score/q_*) 은 이 360° 방향을 씀
def closing_dir_deg(calib, j):
    """자세 j (roll 포함) 에서 닫히는 방향 벡터를 위에서 본 각도 (°, 0~360, 로봇 x 축 기준 반시계)"""
    d = _closing_dirs(calib, j, [j["wrist_roll"]])[:, 0]
    return float(np.degrees(np.arctan2(d[1], d[0])) % 360.0)


def wrap180(deg):
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def roll_for_dir(calib, j, phi, arm=None, step=0.5):
    """자세 j 에서 닫히는 방향이 phi (°, 0~360, 부호 있음) 가 되는 wrist_roll → (roll, 남은 오차 °)"""
    lo, hi = arm.limits("wrist_roll") if arm is not None else (-179.0, 179.0)
    rolls = np.arange(lo, hi, step)
    d = _closing_dirs(calib, j, rolls)
    err = np.abs(wrap180(np.degrees(np.arctan2(d[1], d[0])) - phi))
    k = int(np.argmin(err))
    return float(rolls[k]), float(err[k])
