# =====================================================================
# grasp_calc.py : 정중앙 자세 (카메라 수직, 150mm) 에서 집기 자세 정하기 + 실행
#   1) observe   : depth + 마스크 → 로봇 좌표 1mm 높이 지도 (물체 주변 128mm) → 윗면·받침면·높이·쌓임·기울기·짧은 축·폭
#   2) make_plan : 키보드 시연 데이터 (demo_data/, demo_db.py) 에서 '비슷한 시연' 의 물체 기준 집기 값
#                  (고정 손가락 위치 along·perp, 깊이/높이, 기울기, 닫는 축, 움직이는 손가락 쪽, 벌림)
#                  → 후보 (닫는 축 ± 작은 각도 × 양쪽) → IK·roll·손가락 자리 충돌·접근 확인 → 점수 가장 높은 것
#        SO-101 은 손가락 하나만 움직임 (FK 끝 = 고정 손가락) → 닫는 방향 phi 는 0~360° (고정 손가락 쪽까지)
#   3) execute   : 집기 전 자세 → 천천히 내려감 (막히면 멈춤) → 닫기 → 들기 → 그리퍼 각도로 성공 판단
#   ⚠️ 클래스 시연이 없으면 집지 않음 (capstone 값은 쓰지 않음 — 예전 버전 backup/grasp_calc.py.bak_capstone_cfg, backup/pick_config_capstone.json)
#   ⚠️ 서보 통신은 메인 스레드에서만.  보정 (cam_to_base.json) 은 roll = 초기 자세 값일 때만 맞음 → 관찰은 정중앙 자세 (roll = home) 에서
# =====================================================================
import copy
import json
import time

import cv2
import numpy as np

import auto as A
import demo_db as DB
import geometry as G
import heightmap as H
import motion as M

CONFIG_FILE = A.ROOT / "pick_config.json"
VIEW_MIN_DEPTH = 115.0           # 이보다 가까운 depth = 그리퍼 손가락 (빼고 계산)
TARGET_PAD = 3                   # 충돌 검사에서 타깃 마스크를 이만큼(mm) 넓혀서 뺌 (마스크 가장자리 어긋남)
FINGER_HALF_LEN = 35.0           # 충돌 검사 : 손가락이 벌어져 내려갈 자리 = 닫는 방향으로 ± mm
FINGER_HALF_W = 12.0             #             그 옆으로 ± mm
CLEAR_MM = 3.0                   # 그 자리에 집는 높이보다 이만큼(mm) 넘게 높은 다른 것이 있으면 충돌
BLOCK_MM = 20.0                  # 내려간 뒤 그리퍼 끝이 목표보다 이만큼(mm) 넘게 높으면 막힌 것
LIFT_MM = 40.0                   # 잡은 뒤 들어 올리는 높이
SETTLE = dict(timeout=2.0, min_sec=0.1, n_still=4)   # 정지 대기 (약 0.12초)
DRAW_FINGER = (10.0, 14.0)       # 화면 표시용 손가락 크기 (닫는 방향 mm, 옆 mm)
SPAN_EXTRA = 6.0                 # 움직이는 손가락 (벌린 자리) ≈ 고정 손가락에서 2 × 여유 + 이만큼 (mm, 추정)

DEFAULT_CONFIG = {
    "_note": "클래스별 집기 값은 demo_data (키보드 시연) 에서 옴. 여기는 이름·놓는 곳·공통 설정만. 고치면 다음 계산부터 바로 적용",
    "classes": {
        "0": {"name": "beige block", "drop_xyz": [0.0, 110.0, 70.0]},       # 받침대 바로 왼쪽 (카메라 화면 밖)
        "1": {"name": "green adapter", "drop_xyz": [0.0, -110.0, 70.0]},    # 받침대 바로 오른쪽
    },
    "fixed_depth_mm": 8.0,
    "cam_offset_mm": [0.0, 0.0, 0.0],
    "_cam_offset_note": "집기 위치 보정 (카메라 좌표 mm : X 화면 오른쪽, Y 화면 아래, Z 카메라 앞 = 아래)",
    "tip_z_offset_mm": 0.0,
    "pitches": [70.0, 80.0, 90.0],
    "_pitch_note": "시연 기울기를 먼저 쓰고, 안 닿으면 이 목록에서 시연 값과 가까운 것부터",
    "side_bonus": 0.5,
    "_side_note": "시연에서 그 쪽 (움직이는 손가락 아래/위/수평) 을 쓴 비율 × 이 값 만큼 점수. roll 회전 1° 당 -0.002",
    "moving_finger_min_mm": -10.0,
    "yaw_variants": [0.0, -12.0, 12.0],
    "approach_mm": [50.0, 40.0, 30.0],
    "tilt_skip_deg": 20.0,
    "_tilt_note": "이보다 기운 물체는 그 클래스에 비슷하게 기운 시연 (이 기울기 - 10° 이상) 이 있을 때만 집음",
    "min_above_support_mm": 2.0,
}


# ---------------- 설정표 ----------------
def load_config():
    """pick_config.json (없으면 기본값으로 만듦).  파일에 없는 키는 기본값으로 채움"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        user = json.loads(CONFIG_FILE.read_text())
        for k, v in user.items():
            if k == "classes":
                for c, p in v.items():
                    cfg["classes"].setdefault(c, {}).update(p)
            else:
                cfg[k] = v
    else:
        CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    return cfg


def class_cfg(cfg, cls, mode="normal"):
    """모드 swap_class : 다른 클래스의 설정으로 (클래스 구별을 끈 비교 실험)"""
    keys = sorted(cfg["classes"])
    c = str(cls)
    if mode == "swap_class" and len(keys) >= 2 and c in keys:
        c = keys[(keys.index(c) + 1) % len(keys)]
    return c, cfg["classes"].get(c, cfg["classes"][keys[0]])


# ---------------- 1) 관찰 ----------------
def pick_target(objects, cam):
    """정중앙 자세 : 광축 (주점) 에 가장 가까운 물체 번호 (손가락 거리 검출 제외) 또는 None"""
    best = None
    for k, o in enumerate(objects):
        if o["depth"] is None or o["depth"] < VIEW_MIN_DEPTH:
            continue
        d = np.hypot(o["center"][0] - cam.ppx, o["center"][1] - cam.ppy)
        if best is None or d < best[0]:
            best = (d, k)
    return None if best is None else best[1]


def short_axis(cell_xy, mask):
    """윗면 마스크 → (짧은 축 방향 °, 0~180, 로봇 좌표), (짧은 폭, 긴 폭) mm"""
    xy = cell_xy[mask]
    if len(xy) < 10:
        return 90.0, (0.0, 0.0)
    xy = xy - xy.mean(0)
    _, v = np.linalg.eigh(np.cov(xy.T))
    major = v[:, 1]
    proj = xy @ v
    ext = np.percentile(proj, 97, axis=0) - np.percentile(proj, 3, axis=0)
    return float((np.degrees(np.arctan2(major[1], major[0])) + 90.0) % 180.0), (float(ext[0]), float(ext[1]))


def surface_tilt(pts, top_z):
    """윗면 점들 (윗면 15mm 안) 의 평면 기울기 (°, 0 = 수평)"""
    p = pts[pts[:, 2] >= top_z - 15.0]
    if len(p) < 50:
        return 0.0
    if len(p) > 3000:
        p = p[np.random.default_rng(0).choice(len(p), 3000, replace=False)]
    n, _ = G.fit_plane(p.astype(np.float64), thresh=1.5, iters=150)
    return float(np.degrees(np.arccos(min(1.0, abs(n[2])))))


def observe(depth_mm, objects, joints, calib, cam, k):
    """물체 k 주변 → 집기 계산에 필요한 값 dict 또는 None"""
    o = objects[k]
    x1, y1, x2, y2 = o["box"].astype(int)
    pad = int(H.CROP_MM / 2 * cam.fx / max(o["depth"], 50.0))
    h, w = depth_mm.shape
    roi = (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))
    Pc, (v, u) = H.cam_points(depth_mm, cam, 1, roi, min_depth=VIEW_MIN_DEPTH)
    R, t = calib.cam_pose(joints)
    Pb = Pc @ R.T.astype(np.float32) + t.astype(np.float32)
    lab = H.point_labels(objects, v, u, len(Pb))
    pts = Pb[lab == k]
    if len(pts) < 30:
        return None
    crop, tmask, omask = H.object_crop(Pb, lab, k, np.median(pts[:, :2], axis=0))
    info = H.target_info(Pb, lab, k, crop, tmask)
    if info is None:
        return None
    rr, cc = np.mgrid[0:crop.rows, 0:crop.cols]
    x, y = crop.xy(rr, cc)
    cell_xy = np.stack([x, y], axis=-1)
    psi0, (short, long_) = short_axis(cell_xy, info["tmask_top"])
    kk = 2 * TARGET_PAD + 1
    info.update(k=k, cls=int(o["cls"]), conf=float(o["conf"]), crop=crop, tmask=tmask, omask=omask, cell_xy=cell_xy, R_bc=R,
                psi0=psi0, short=short, long=long_, tilt=surface_tilt(pts, info["top_z"]),
                tmask_pad=cv2.dilate(info["tmask_top"].astype(np.uint8), np.ones((kk, kk), np.uint8)).astype(bool))
    return info


# ---------------- 2) 계획 ----------------
def obstacle_margin(t, tip, phi):
    """손가락이 내려갈 자리 (tip 중심, 닫는 방향 ±FINGER_HALF_LEN, 옆 ±FINGER_HALF_W) 에서
    타깃이 아닌 가장 높은 것과 집는 높이의 차이 (mm, 클수록 여유).  아무것도 없으면 +inf"""
    a = np.radians(phi)
    d = np.array([np.cos(a), np.sin(a)])
    rel = t["cell_xy"] - tip[:2]
    along, across = rel @ d, rel @ np.array([-d[1], d[0]])
    hgt = t["crop"].height
    box = (np.abs(along) <= FINGER_HALF_LEN) & (np.abs(across) <= FINGER_HALF_W) & ~t["tmask_pad"] & np.isfinite(hgt)
    return float(tip[2] - hgt[box].max()) if box.any() else float("inf")


def grasp_params(t, cfg, mode="normal"):
    """시연 DB → 이 물체에 쓸 값.  그 클래스 시연이 없으면 None
    mode swap_class : 다른 클래스의 시연으로 (클래스 구별을 끈 비교 실험),  fixed_depth : 깊이를 늘 fixed_depth_mm"""
    cname, c = class_cfg(cfg, t["cls"], mode)
    pred = DB.predict(t, int(cname))
    if pred is None:
        return None
    hgt = max(float(t["height"]), 3.0)
    below = float(np.clip(pred["below_frac"] * hgt, 0.5, hgt - 0.5))
    if mode == "fixed_depth":                               # 깊이 계산을 끈 비교 실험 : 늘 같은 깊이
        below = float(cfg["fixed_depth_mm"])
    off = t["R_bc"] @ np.asarray(cfg.get("cam_offset_mm", [0.0, 0.0, 0.0]), float)   # 카메라 좌표 보정 → 로봇 좌표
    z = max(t["top_z"] - below, t["support_z"] + cfg["min_above_support_mm"]) + float(off[2]) + float(cfg.get("tip_z_offset_mm", 0.0))
    return {"cfg_class": cname, "cfg_name": c.get("name", f"cls{cname}"), "below": below, "z": float(z),
            "along": pred["along"], "perp": pred["perp"], "open": pred["open"], "offset_xy": off[:2].astype(float),
            "pitch_demo": pred["pitch"], "axis": pred["axis"], "side_vote": pred["side"],
            "db": {"n": pred["n"], "wsum": pred["wsum"], "level": pred["level"], "nearest": pred["nearest"]}}


def make_plan(t, calib, arm, ref, cfg, mode="normal"):
    """후보 전부 → 되는 것 중 점수 가장 높은 계획 dict (ok=True) 또는 ok=False + why"""
    kin = calib.kin
    gp = grasp_params(t, cfg, mode)
    out = {"ok": False, "why": "", "params": gp, "mode": mode, "reasons": {}}
    if gp is None:
        out["why"] = f"cls{class_cfg(cfg, t['cls'], mode)[0]} demos 0 -> python3 demo.py"
        return out
    if t["tilt"] > cfg["tilt_skip_deg"] and DB.max_tilt(int(gp["cfg_class"])) < t["tilt"] - 10.0:
        out["why"] = f"tilted {t['tilt']:.0f}deg (no similar demo)"
        return out
    lo_g, hi_g = arm.limits("gripper")
    base = dict(ref)
    base["gripper"] = float(np.clip(gp["open"], lo_g, hi_g))
    pitches = [round(gp["pitch_demo"], 1)] + sorted(cfg["pitches"], key=lambda p: abs(p - gp["pitch_demo"]))
    axes = sorted(gp["axis"], key=lambda a: -gp["axis"][a])          # 시연에서 많이 쓴 닫는 축부터
    cx, cy = t["center"][:2]
    best = None
    for axis in axes:
        for side in (0.0, 180.0):
            for dyaw in cfg["yaw_variants"]:
                phi = (t["psi0"] + axis + side + dyaw) % 360.0
                a = np.radians(phi)
                d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
                xy = np.array([cx, cy]) + gp["along"] * d + gp["perp"] * n + gp["offset_xy"]
                tip = np.array([xy[0], xy[1], gp["z"]])
                margin = obstacle_margin(t, tip, phi)
                if margin < -CLEAR_MM:
                    out["reasons"]["collision"] = out["reasons"].get("collision", 0) + 1
                    continue
                for pi, pitch in enumerate(pitches):
                    j = kin.ik(tip, pitch, base)
                    if j is None or not G.in_limits(arm, j, G.MOVE_JOINTS):
                        out["reasons"]["ik"] = out["reasons"].get("ik", 0) + 1
                        continue
                    roll, err = G.roll_for_dir(calib, j, phi, arm)
                    if err > 3.0:
                        out["reasons"]["roll"] = out["reasons"].get("roll", 0) + 1
                        continue
                    j["wrist_roll"] = roll
                    d3 = G._closing_dirs(calib, j, [roll])[:, 0]
                    z_moving = tip[2] - (2.0 * gp["along"] + SPAN_EXTRA) * d3[2]
                    if z_moving < t["support_z"] + cfg.get("moving_finger_min_mm", -10.0):
                        out["reasons"]["finger_low"] = out["reasons"].get("finger_low", 0) + 1
                        continue
                    pre, up = None, None
                    for u in cfg["approach_mm"]:
                        p = kin.ik(tip + [0.0, 0.0, u], pitch, j)
                        if p is not None and G.in_limits(arm, p):
                            pre, up = p, u
                            break
                    if pre is None:
                        out["reasons"]["approach"] = out["reasons"].get("approach", 0) + 1
                        continue
                    side_name = "moving_lower" if d3[2] > 0.05 else ("moving_higher" if d3[2] < -0.05 else "level")
                    score = (-0.3 * min(pi, 1) - 0.02 * abs(pitch - gp["pitch_demo"]) + 0.6 * gp["axis"].get(axis, 0.0)
                             + cfg.get("side_bonus", 0.5) * gp["side_vote"].get(side_name, 0.0)
                             - 0.05 * abs(dyaw) + 0.02 * min(margin, 30.0) - 0.002 * abs(roll - ref["wrist_roll"]))
                    if best is None or score > best["score"]:
                        best = {"grasp": j, "pre": pre, "tip": tip, "up": up, "phi": phi, "pitch": pitch, "roll": roll,
                                "z_moving": float(z_moving), "side_name": side_name, "d3z": float(d3[2]), "axis": axis,
                                "dyaw": dyaw, "side": side, "margin": margin, "score": score, "d": d}
                    break                                   # 이 방향은 시연에 가장 가까운 기울기로 충분
    if best is None:
        out["why"] = "no plan " + " ".join(f"{k}:{v}" for k, v in out["reasons"].items())
        return out
    out.update(best, ok=True)
    return out


# ---------------- 화면 표시 ----------------
def overlay(plan, t, calib, joints, cam):
    """웹 화면에 그릴 것 (픽셀 좌표·글자) — 메인 스레드에서 계산해서 넘김"""
    lines = []
    if t is not None:
        gp = plan["params"] if plan else None
        lines.append(f"cls{t['cls']} {gp['cfg_name'] if gp else ''}  h {t['height']:.1f}mm  top {t['top_z']:.0f}  support {t['support_z']:.0f}"
                     + ("  STACKED" if t["stacked"] else ""))
        lines.append(f"short {t['short']:.0f} x long {t['long']:.0f}mm  tilt {t['tilt']:.0f}deg")
    if plan is None:
        return {"lines": lines, "ok": False}
    gp = plan["params"]
    if gp is None:
        lines.append(f"NO GRASP : {plan['why']}")
        return {"lines": lines, "ok": False}
    lines.append(f"demos {gp['db']['n']} ({gp['db']['level']}, w {gp['db']['wsum']})  nearest {gp['db']['nearest']}")
    lines.append(f"depth {-gp['below']:+.1f}mm (z {gp['z']:.0f})  jaw +{gp['along']:.1f}mm  open {gp['open']:.0f}deg"
                 + ("" if plan["mode"] == "normal" else f"  MODE {plan['mode']}"))
    if not plan["ok"]:
        lines.append(f"NO GRASP : {plan['why']}")
        return {"lines": lines, "ok": False}
    lines.append(f"phi {plan['phi']:.0f}  pitch {plan['pitch']:.0f}  roll {plan['roll']:.0f}  margin {min(plan['margin'], 99):.0f}mm"
                 f"  {plan['side_name']}  [g] grasp")
    tip, d = plan["tip"], plan["d"]
    n = np.array([-d[1], d[0]])
    span = 2.0 * gp["along"] + SPAN_EXTRA                   # 움직이는 손가락 (벌린 자리) ≈ 고정 손가락에서 닫는 반대쪽으로
    moving = tip[:2] - span * d

    def px(xy, z=None):
        P = np.array([xy[0], xy[1], gp["z"] if z is None else z])
        return G.cam_to_pixel(calib.base_to_cam(P, joints), cam)

    def box(c):
        fl, fw = DRAW_FINGER[0] / 2, DRAW_FINGER[1] / 2
        return [px(c + sa * fl * d + sb * fw * n).tolist() for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

    return {"lines": lines, "ok": True, "fixed": box(tip[:2]), "moving": box(moving),
            "arrow": [px(moving).tolist(), px(tip[:2]).tolist()], "center": px(t["center"][:2], t["top_z"]).tolist()}


def draw_overlay(img, ov):
    if not ov:
        return img
    if ov.get("ok"):
        cv2.polylines(img, [np.int32(ov["moving"])], True, (255, 255, 0), 2)     # 움직이는 손가락 (하늘)
        cv2.polylines(img, [np.int32(ov["fixed"])], True, (0, 255, 255), 2)      # 고정 손가락 (노랑)
        a, b = ov["arrow"]
        cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 0, 255), 2, tipLength=0.15)
        cv2.circle(img, tuple(int(v) for v in ov["center"]), 4, (255, 255, 255), -1)
    y = img.shape[0] - 12 - 22 * (len(ov["lines"]) - 1)
    for s in ov["lines"]:
        A.put_text(img, s, (10, y), 0.5, (0, 255, 0) if ov.get("ok") else (0, 128, 255), 1)
        y += 22
    return img


# ---------------- 3) 실행 ----------------
def grip_test(arm, kin):
    held, grip_at, grip_hold = M.close_gripper(arm)
    M.raise_tip(arm, kin, LIFT_MM)
    time.sleep(0.15)                                        # 들자마자 미끄러지는지 볼 시간
    now = M.read_avg(arm, n=3)
    dropped = held and now is not None and now["gripper"] < grip_hold + M.DROP_MARGIN
    result = "held" if held and not dropped else ("dropped" if dropped else ("empty" if grip_at <= M.GRIP_EMPTY else "not_closed"))
    return {"success": result == "held", "result": result, "grip_at": float(grip_at), "grip_hold": float(grip_hold)}


def execute(arm, calib, plan, t):
    """집기 전 자세 → 천천히 내려감 → 닫기 → 들기 → 결과 dict"""
    kin = calib.kin
    arm.set_torque_limit(A.ARM_TORQUE)
    safe_z = min(kin.tip(plan["pre"])[2] - 5.0, t["top_z"] + 25.0)
    if not M.safe_move(arm, kin, plan["pre"], safe_z):
        return {"success": False, "result": "path", "grip_at": None, "grip_hold": None, "tip_actual": None}
    M.wait_still(arm, **SETTLE)
    arm.set_torque_limit(A.ALIGN_TORQUE)                    # 내려가다 부딪혀도 세게 누르지 않게
    M.move(arm, plan["grasp"], M.SLOW_SPEED, timeout=3.0)  # 물체 가까이는 느리게 (그대로)
    M.wait_still(arm, **SETTLE)
    now = M.read_avg(arm, n=3)
    tip_actual = kin.tip(now) if now else None
    arm.set_torque_limit(A.ARM_TORQUE)
    if tip_actual is not None and tip_actual[2] - plan["tip"][2] > BLOCK_MM:
        M.raise_tip(arm, kin, plan["up"])
        return {"success": False, "result": "blocked", "grip_at": None, "grip_hold": None,
                "tip_actual": tip_actual.round(2).tolist()}
    r = grip_test(arm, kin)
    r["tip_actual"] = None if tip_actual is None else tip_actual.round(2).tolist()
    return r


def place(arm, calib, drop_xyz, open_deg, min_z):
    """잡은 물체를 클래스 자리 위로 옮겨서 놓음 → 놓은 곳 이름.  못 가면 그 자리에서 놓음"""
    kin = calib.kin
    for pitch in (90.0, 80.0, 70.0, 60.0):
        j = kin.ik(np.asarray(drop_xyz, float), pitch, arm.goal)
        if j is not None and G.in_limits(arm, j, G.MOVE_JOINTS):
            if M.safe_move(arm, kin, j, min_z):
                M.wait_still(arm, **SETTLE)
                M.release_gripper(arm, open_deg, wait=0.25)
                M.raise_tip(arm, kin, 30.0)
                return "zone"
            break
    M.release_gripper(arm, open_deg, wait=0.25)
    M.raise_tip(arm, kin, 30.0)
    return "here"
