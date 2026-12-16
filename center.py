# =====================================================================
# center.py : 감지한 맨 위 물체를 D405 화면 정중앙에 (카메라 수직 아래, 물체 윗면까지 150mm)
#   A) 초기 자세에서 맨 위 물체를 잼 → 보정 (cam_to_base.json) 으로 로봇 좌표
#      → '카메라가 수직 아래 + 광축이 물체를 지남 + 거리 150mm' 자세를 IK 로 풀어서 한 번에 이동 (위로 올렸다가 옆으로)
#   B) 그 자세에서 다시 찍어서 광축에서 벗어난 양 (mm) 을 잼 → 목표를 고쳐서 다시 이동
#      → 옆으로 3mm 안 + 거리 150 ± 3mm 안이면 끝 (고치기는 최대 3번)
#   '정중앙' = 광축 (D405 color 의 주점 ppx, ppy).  화면 한가운데 (w/2, h/2) 와 몇 px 다름 → 웹에 노란 X 로 표시
#   카메라 수직 : 그리퍼 기울기를 보정값 (R_gc) 으로 계산해서 정함. roll 은 초기 자세 값 그대로 (보정이 roll = 초기 자세일 때만 맞음)
#
#   실행 (Orin Nano) : cd ~/so101_last && python3 center.py        웹 : http://<Orin IP>:8000
#   키 (초기 자세) : [space] 맨 위 물체 가운데 맞추기  [q] 끝
#   키 (맞춘 뒤)   : [c] 여기서 다시 맞추기 (B 만)  [h] 초기 자세로  [q] 초기 자세로 간 뒤 끝
#   기록 : center_data/log.jsonl (한 번 = 한 줄 : A 오차, B 고치기마다 오차, 최종 자세)
#   ⚠️ 서보 통신은 메인 스레드에서만 (auto.py 와 같음).  멈춤 : Ctrl+C (토크 켜진 채 그 자리에 멈춤)
# =====================================================================
import argparse
import json
import time

import cv2
import numpy as np

import auto as A
import geometry as G
import motion as M

LOG_DIR = A.ROOT / "center_data"
VIEW_DIST = 150.0                # 카메라 ~ 물체 윗면 거리 (mm). D405 최소 약 70mm, 그리퍼 손가락이 약 70~110mm 에 보임
DIST_FALLBACK = (0.0, 10.0, 20.0, 30.0)   # 그 거리로 못 가면 이만큼 더 멀리서 (mm) — 바뀌면 터미널에 경고
TOL_MM = 3.0                     # 옆으로 (광축에서) 이 거리 안이고, 거리 오차도 이 안이면 끝
MAX_FIX = 5                      # B : 고치기 최대 횟수 (3 → 5, 2026-12-16 사용자 요청)
VIEW_CLEAR = 25.0                # 관찰 자세에서 그리퍼 끝이 물체 윗면보다 이만큼(mm) 위에 있어야 함
HOME_MIN_DEPTH = 120.0           # 초기 자세에서 카메라와 이보다 가까운 검출은 무시 (그리퍼 손가락)
VIEW_MIN_DEPTH = 115.0           # 관찰 자세에서도 같은 이유 (heightmap.SELF_MM 과 같은 값)
HOME_N = 6                       # 초기 자세에서 물체를 잴 프레임 수 (평균)
VIEW_N = 3                       # 관찰 자세에서 물체를 잴 프레임 수 (평균) — 150mm 에서 depth 중간값 흔들림은 1mm 안이라 3장이면 충분
SETTLE = dict(timeout=2.0, min_sec=0.1, n_still=4)   # 정지 대기 : 0.15° 안 움직임 4번 연속 (약 0.12초)
NUDGE_SPEED = 1200               # B 고치기 이동 속도 (작게 움직여서 빨라도 됨)
EXPECT_PX = 120.0                # 관찰 사진에서 물체가 예상 위치에서 이만큼(px) 넘게 떨어져 있으면 경고 (다른 물체일 수 있음)
JUMP_LIMIT_MM = 40.0             # B : 한 번 고칠 때 물체 위치 추정이 이만큼 넘게 바뀌면 다른 물체로 보고 멈춤
A_WARN_MM = 15.0                 # A 이동 직후 오차가 이보다 크면 보정이 많이 틀어진 것 → 경고
NUDGE_MAX_DEG = 6.0              # B : 한 번 고칠 때 관절마다 명령을 더 미는 최대 각도 (°)
WORSE_MM = 8.0                   # B : 고쳤는데 오차가 이만큼 넘게 커지면 멈춤 (다른 물체로 바뀐 경우)
                                 #     2mm 였을 때 실제 팔에서 유격으로 6.3→8.8mm 흔들림에 멈춤 (2026-12-16) → 8mm


# ---------------- 카메라 수직 자세 ----------------
def vertical_pitch(calib, ref):
    """카메라 광축이 수직 아래에 가장 가까워지는 그리퍼 기울기 (°) → (기울기, 남는 기울어짐 °)
    광축 방향은 pan 과 상관없이 그리퍼 기울기 (lift+elbow+flex) 로만 정해짐 → 한 번만 계산"""
    a = calib.R_gc[:, 2]                                    # 광축 (그리퍼 좌표)
    best = None
    for p in np.arange(0.0, 120.0, 0.05):
        j = dict(ref)
        j.update(shoulder_pan=0.0, shoulder_lift=0.0, elbow_flex=0.0, wrist_flex=float(p))
        R, _ = calib.kin.frame(j)
        v = R @ a
        tilt = float(np.degrees(np.arccos(np.clip(-v[2] / np.linalg.norm(v), -1.0, 1.0))))
        if best is None or tilt < best[1]:
            best = (float(p), tilt)
    return best


def cam_tilt(calib, j):
    """자세 j 에서 광축이 수직 아래에서 기운 각도 (°)"""
    v = calib.cam_pose(j)[0][:, 2]
    return float(np.degrees(np.arccos(np.clip(-v[2] / np.linalg.norm(v), -1.0, 1.0))))


def view_ref(home, pitch):
    """초기 자세에서 그리퍼 기울기만 pitch 로 바꾼 기준 자세 (roll·그리퍼는 초기 자세 그대로)"""
    ref = dict(home)
    ref["wrist_flex"] = pitch - home["shoulder_lift"] - home["elbow_flex"]
    return ref


def solve_view(calib, arm, P, ref, dist):
    """물체 윗면 P (로봇 좌표) 를 광축 위 dist mm 에 두는 자세 (카메라 수직) → (자세, 실제 거리) 또는 None
    dist 로 안 되면 (못 풂 / 관절 범위 밖 / 그리퍼 끝이 너무 낮음) 조금씩 더 멀리서"""
    for extra in DIST_FALLBACK:
        v = G.solve_view_pose(calib, P, dist + extra, ref, arm)
        if v is not None and calib.kin.tip(v)[2] >= P[2] + VIEW_CLEAR:
            return v, dist + extra
    return None


# ---------------- 재기 ----------------
def measure_view(vision, calib, cam, P, read):
    """관찰 자세에서 물체 하나 : P (로봇 좌표 추정) 가 보여야 할 픽셀에 가장 가까운 물체 → measure_target 결과 또는 None"""
    exp = G.cam_to_pixel(calib.base_to_cam(P, read), cam)
    t = M.measure_target(vision, n=VIEW_N, near=exp, min_depth=VIEW_MIN_DEPTH)
    if t is not None:
        t["expected_uv"] = exp
        t["off_px"] = float(np.hypot(*(t["center"] - exp)))
    return t


def r(v, nd=2):
    return [round(float(x), nd) for x in v]


# ---------------- 가운데 맞추기 ----------------
def nudge(arm, cmd, read, target):
    """B 고치기 : '가야 할 자세 - 실제로 읽은 자세' 만큼 명령을 더 밀어줌 → (보낸 명령, 읽은 값)
    move_exact 로 목표를 다시 보내면 관절 0.5° 안 (카메라 약 3~4mm) 에서 '도착' 으로 보고 안 움직여서
    같은 오차에 머묾 (2026-12-16 실제 : 옆 3.0mm·거리 -4.4mm 그대로 3번) → 처짐·유격이 남아도 실제 위치를 목표로"""
    new = dict(cmd)
    for n in G.MOVE_JOINTS:
        new[n] = cmd[n] + float(np.clip(target[n] - read[n], -NUDGE_MAX_DEG, NUDGE_MAX_DEG))
    M.move(arm, new, NUDGE_SPEED)
    M.wait_still(arm, **SETTLE)
    return dict(arm.goal), M.read_avg(arm, n=3)


def run_b(arm, calib, vision, monitor, cam, P, ref, dist, cmd, read, res):
    """B : 지금 자세 (cmd 보낸 값, read 읽은 값) 에서 재고 → 고치기 반복.  res (dict) 에 기록 → res"""
    kin = calib.kin
    prev = None
    for k in range(MAX_FIX + 1):
        monitor.state = f"CHECK {k}/{MAX_FIX}"
        t = measure_view(vision, calib, cam, P, read)
        if t is None:
            res["why"] = "물체를 못 찾음 (관찰 자세)"
            return res
        X, Y, Z = (float(v) for v in t["xyz"])
        lat, dz = float(np.hypot(X, Y)), Z - dist
        P_new = calib.cam_to_base(t["xyz"], read)           # 가까이서 다시 잰 위치 (읽은 관절 = 실제 카메라 자세)
        step = {"k": k, "lateral_mm": round(lat, 2), "dist_err_mm": round(dz, 2), "xyz_cam": r(t["xyz"]),
                "P_base": r(P_new), "off_px": round(t["off_px"], 1), "cls": t["cls"], "conf": round(t["conf"], 3),
                "cam_tilt": round(cam_tilt(calib, read), 2), "cmd": {n: round(cmd[n], 3) for n in arm.names},
                "read": {n: round(read[n], 3) for n in arm.names}}
        res["steps"].append(step)
        tag = ("지금 자리" if res.get("recenter") else "A 이동 직후") if k == 0 else f"고치기 {k}번 뒤"
        print(f"   📏 {tag} : 옆 {lat:.1f}mm (X {X:+.1f}, Y {Y:+.1f}) | 거리 {Z:.1f}mm ({dz:+.1f}) | 카메라 기울기 {step['cam_tilt']:.1f}°")
        if t["off_px"] > EXPECT_PX:
            print(f"   ⚠️ 물체가 예상 위치에서 {t['off_px']:.0f}px 떨어져 있음 (다른 물체일 수 있음)")
        if k == 0 and not res.get("recenter"):
            res["a_err_mm"] = round(lat, 2)
            if lat > A_WARN_MM:
                print(f"   ⚠️ A 오차가 {A_WARN_MM:.0f}mm 보다 큼 → 보정 (cam_to_base.json) 이 많이 틀어졌을 수 있음")
        if lat <= TOL_MM and abs(dz) <= TOL_MM:
            res.update(ok=True, fixes=k, final=step)
            return res
        err = float(np.hypot(lat, dz))
        if prev is not None and err > prev + WORSE_MM:
            res["why"] = f"고쳤는데 오차가 커짐 ({prev:.1f} → {err:.1f}mm)"
            return res
        if k == MAX_FIX:
            res["why"] = f"{MAX_FIX}번 고쳐도 {TOL_MM:.0f}mm 안으로 안 들어옴"
            return res
        if np.linalg.norm(P_new - P) > JUMP_LIMIT_MM:
            res["why"] = f"물체 위치 추정이 {np.linalg.norm(P_new - P):.0f}mm 바뀜 (다른 물체?)"
            return res
        prev, P = err, P_new
        s = G.solve_view_pose(calib, P, dist, ref, arm)
        if s is None or kin.tip(s)[2] < P[2] + VIEW_CLEAR:
            res["why"] = "고친 자세를 못 구함 (팔이 닿지 않거나 그리퍼 끝이 너무 낮음)"
            return res
        monitor.state = f"FIX {k + 1}/{MAX_FIX}"
        cmd, read = nudge(arm, cmd, read, s)
        if read is None:
            res["why"] = "관절 읽기 실패"
            return res
    return res


def center_on_target(arm, calib, vision, monitor, home, cam, pitch, dist=VIEW_DIST, near=None, known=None):
    """초기 자세에서 맨 위 물체 → 화면 정중앙 (A + B).  팔은 마지막 자세에 멈춘 채로 둠
    → 기록 dict (ok, why, P_home, dist, a_err_mm, fixes, steps, final ...)"""
    kin = calib.kin
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": False, "why": "", "target_dist": dist,
           "pitch": round(pitch, 2), "tol_mm": TOL_MM, "steps": []}

    # ---------- A-1) 초기 자세에서 맨 위 물체 ----------
    if known is not None:                                   # 이미 잰 위치 (sorter.py 스캔) → 다시 재지 않음
        tgt, P = {"cls": known["cls"], "conf": known["conf"]}, np.asarray(known["P"], float)
    else:
        monitor.state = "MEASURE (home)"
        M.wait_still(arm, **SETTLE)
        home_read = M.read_avg(arm, n=5)
        tgt = M.measure_target(vision, n=HOME_N, near=near, min_depth=HOME_MIN_DEPTH)   # near = (u, v) px 를 주면 그 물체 (없으면 맨 위)
        if tgt is None or home_read is None:
            res["why"] = "맨 위 물체가 안 보임 (초기 자세)"
            return res
        P = calib.cam_to_base(tgt["xyz"], home_read)
    res.update(P_home=r(P), home_cls=tgt["cls"], home_conf=round(tgt["conf"], 3))
    print(f"🎯 cls{tgt['cls']} {tgt['conf']:.2f} | 로봇 좌표 {np.round(P, 1).tolist()} mm")

    # ---------- A-2) 카메라 수직, 광축 위 dist ----------
    ref = view_ref(home, pitch)
    sol = solve_view(calib, arm, P, ref, dist)
    if sol is None:
        res["why"] = "관찰 자세를 못 구함 (팔이 닿지 않는 위치)"
        return res
    view, d = sol
    if d != dist:
        print(f"   ⚠️ {dist:.0f}mm 로는 못 가서 {d:.0f}mm 에서 봄")
    res["dist"] = d
    monitor.state = "MOVING TO VIEW"
    if not M.safe_move(arm, kin, view, P[2] + M.SAFE_CLEAR):   # 그리퍼 끝이 물체 윗면 30mm 위로 지나가게 (안 되면 위로 먼저)
        res["why"] = "관찰 자세로 가는 안전한 길이 없음"
        return res
    M.wait_still(arm, **SETTLE)                             # 남은 처짐은 B 의 nudge 가 바로잡음 (move_exact 의 반복 대기 생략)
    cmd, read = dict(arm.goal), M.read_avg(arm, n=3)
    if read is None:
        res["why"] = "관절 읽기 실패"
        return res

    # ---------- B) 재고 → 고치기 ----------
    return run_b(arm, calib, vision, monitor, cam, P, ref, d, cmd, read, res)


def recenter_here(arm, calib, vision, monitor, cam, home, pitch, last):
    """맞춘 자세에서 B 만 다시 (물체를 조금 옮겼을 때 등).  last = 직전 기록"""
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": False, "why": "", "target_dist": last["target_dist"],
           "dist": last.get("dist", last["target_dist"]), "pitch": round(pitch, 2), "tol_mm": TOL_MM,
           "steps": [], "recenter": True}
    M.wait_still(arm, **SETTLE)
    read = M.read_avg(arm, n=3)
    if read is None:
        res["why"] = "관절 읽기 실패"
        return res
    P = np.array(last["steps"][-1]["P_base"], float)
    ref = view_ref(home, pitch)                             # roll·그리퍼 목표 = 초기 자세 값 (arm.goal 은 처짐 보정이 더해진 명령값)
    return run_b(arm, calib, vision, monitor, cam, P, ref, res["dist"], dict(arm.goal), read, res)


def log_result(res):
    LOG_DIR.mkdir(exist_ok=True)
    with open(LOG_DIR / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")


def report(res):
    if res["ok"]:
        f = res["final"]
        a = f" | A 직후 오차 {res['a_err_mm']:.1f}mm" if "a_err_mm" in res else ""
        print(f"✅ 가운데 맞춤 : 고치기 {res['fixes']}번 | 옆 {f['lateral_mm']:.1f}mm, 거리 오차 {f['dist_err_mm']:+.1f}mm{a}")
    else:
        print(f"✖ 실패 : {res['why']}")


# ---------------- 웹 : 광축 (주점) 표시 ----------------
class CenterMonitor(A.Monitor):
    """auto.Monitor 그대로 + 광축 위치 (주점) 에 노란 X"""

    def draw_color(self, img, objects):
        img = super().draw_color(img, objects)
        c = (int(round(self.camera.ppx)), int(round(self.camera.ppy)))
        cv2.drawMarker(img, c, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 2)
        A.put_text(img, "optical center", (c[0] + 14, c[1] - 10), 0.45, (0, 255, 255))
        return img


# ---------------- 실행 ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=float, default=VIEW_DIST, help="카메라 ~ 물체 윗면 거리 (mm)")
    args = ap.parse_args()

    calib = G.Calibration.load()
    if calib is None:
        raise SystemExit(f"보정 파일 {G.CALIB_FILE} 이 없음 → 먼저 python3 calibrate.py")
    camera = A.D405Thread()
    streamer = A.Streamer(A.PORT)
    arm = A.Arm()
    vision = A.Vision(camera, arm)
    monitor = CenterMonitor(camera, streamer, arm, vision)
    print(f"브라우저에서 http://<Orin IP>:{A.PORT} 로 확인 (Ctrl+C로 종료)")
    print(f"보정 : 점 {calib.info.get('n_points')}개, 오차 RMS {calib.info.get('rms_mm')} mm ({calib.info.get('saved_at')})")

    home = A.load_home(arm)
    h0 = calib.info.get("home_cmd")
    if h0 and max(abs(h0[n] - home[n]) for n in G.MOVE_JOINTS) > 1.0:
        print("⚠️ 초기 자세가 보정할 때와 다름 → calibrate.py 로 다시 보정할 것")
    pitch, tilt = vertical_pitch(calib, home)
    print(f"카메라 수직 : 그리퍼 기울기 {pitch:.2f}° (초기 자세 {A.pitch_of(home):.2f}°) → 광축이 수직에서 {tilt:.2f}° "
          f"(남는 건 카메라가 옆으로 기운 만큼) | 거리 {args.dist:.0f}mm, 멈춤 {TOL_MM:.0f}mm, 고치기 최대 {MAX_FIX}번")

    stats = {"try": 0, "ok": 0}
    moved, last = False, None
    try:
        arm.setup()
        moved = True
        arm.set_torque_limit(A.ARM_TORQUE)
        for s in range(int(A.START_DELAY), 0, -1):
            monitor.state = f"HOME in {s}s"
            print(f"  {s}초 뒤 초기 자세로 이동 … (팔 주변 비우기, 멈추려면 Ctrl+C)")
            time.sleep(1.0)
        if not A.go_home(arm, home):
            raise RuntimeError("초기 자세 도착 실패")
        at_home = True
        with M.Keys() as keys:
            while True:
                if at_home:
                    k = keys.wait(" q", arm, monitor, f"HOME - ok {stats['ok']}/{stats['try']} - [space] center / [q] quit")
                    if k == "q":
                        break
                    res = center_on_target(arm, calib, vision, monitor, home, camera, pitch, args.dist)
                else:
                    k = keys.wait("chq", arm, monitor,
                                  f"{'CENTERED' if last and last['ok'] else 'STOPPED'} - [c] recenter / [h] home / [q] quit")
                    if k in "hq":
                        monitor.state = "GOING HOME"
                        M.go_home_safe(arm, calib.kin, home)
                        at_home = True
                        if k == "q":
                            break
                        continue
                    res = recenter_here(arm, calib, vision, monitor, camera, home, pitch, last)
                stats["try"] += 1
                stats["ok"] += int(res["ok"])
                report(res)
                log_result(res)
                if res["steps"]:                            # 관찰 자세까지 갔음 → 그 자리에서 다음 키
                    last, at_home = res, False
                else:                                       # 초기 자세에서 못 감 → 그대로 초기 자세
                    if not np.allclose([arm.goal[n] for n in G.MOVE_JOINTS], [home[n] for n in G.MOVE_JOINTS], atol=0.5):
                        M.go_home_safe(arm, calib.kin, home)
                    at_home = True
                print(f"   누적 : 성공 {stats['ok']} / 시도 {stats['try']}\n")
    except KeyboardInterrupt:
        print("\n⏹ 멈춤 (Ctrl+C)")
    finally:
        print(f"===== 성공 {stats['ok']} / 시도 {stats['try']} (기록 : {LOG_DIR / 'log.jsonl'}) =====")
        if moved and arm.goal is not None:
            arm.hold()
        monitor.stop()
        vision.stop()
        arm.close()
        camera.stop()
        streamer.close()
