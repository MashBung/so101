# =====================================================================
# calibrate.py : 카메라 → 로봇 보정
#   한 점 = 1) 초기 자세에서 물체 하나를 잼 (윗면 가운데, 카메라 좌표)
#           2) 키보드로 그리퍼 끝을 그 물체 윗면 가운데에 살짝 댐 → Enter (관절 → 그리퍼 끝 로봇 좌표)
#           3) 위로 올라가서 초기 자세로 → 물체를 다른 곳으로 옮김
#   8~10점 (작업 공간 여기저기 + 높이도 다르게 : 상자 위 / 바닥) → [f] 맞추기 → calibration/cam_to_base.json
#
#   실행 (Orin Nano) : cd ~/so101_last && python3 calibrate.py        웹 : http://<Orin IP>:8000
#   키 (초기 자세) : [space] 새 점  [f] 맞추기·저장  [x] 마지막 점 지우기  [u] 오차 가장 큰 점 지우기  [q] 끝
#   키 (조종 중)   : W/S 앞뒤 A/D 좌우 R/F 위아래 T/G 기울기 1/2/3 크기 | Enter 이 자리 기록 / Esc 취소
#                    (먼 곳·높은 곳은 수직으로 닿지 않음 → G 로 조금 눕히면 됨. 기울여도 그리퍼 끝 위치는 계산됨)
#   ⚠️ 물체는 하나만 놓을 것. 그리퍼를 닫은 채, 두 손가락 끝이 만나는 점으로 윗면 가운데를 찍을 것
#   ⚠️ 초기 자세 (calibration/home_pose.json) 를 바꾸면 보정을 다시 해야 함
# =====================================================================
import json
import time

import numpy as np

import auto as A
import geometry as G
import motion as M

MEASURE_N = 15                   # 초기 자세에서 물체를 잴 때 프레임 수 (평균)
START_Z = 110.0                  # 보정 전 : 조종을 시작할 그리퍼 끝 최고 높이 (mm). 수직 그리퍼는 높이 못 올라감 → 안 되면 10mm씩 낮춤
START_ABOVE = 40.0               # 보정 후 : 물체 예상 위치 위 이 높이(mm)에서 조종 시작
MIN_FIT = 4                      # 맞추려면 최소 점 수 (권장 8~10)
HOME_TOL = 1.0                   # 저장된 점의 초기 자세가 지금과 이 각도(°) 넘게 다르면 버림
MIN_OBJ_DEPTH = 120.0            # 초기 자세에서 카메라와 이보다 가까운 검출은 무시 (그리퍼 손가락 약 70~110mm)
SAME_SPOT_MM = 15.0              # 직전 점과 카메라 좌표가 이보다 가까우면 '물체를 안 옮김' 으로 보고 거부
CHECK_MM = 30.0                  # 찍은 점이 지금까지 보정의 예상과 이보다 많이 다르면 저장할지 물어봄


def r3(v):
    return [round(float(x), 3) for x in v]


def save_points(points):
    G.POINTS_FILE.write_text(json.dumps(points, ensure_ascii=False, indent=1) + "\n")


def load_points(home):
    if not G.POINTS_FILE.exists():
        return []
    points = json.loads(G.POINTS_FILE.read_text())
    same = [p for p in points if max(abs(p["home"][n] - home[n]) for n in G.MOVE_JOINTS) < HOME_TOL]
    if len(same) != len(points):
        print(f"⚠️ 저장된 점 {len(points)}개 중 {len(points) - len(same)}개는 초기 자세가 달라서 뺌")
    return same


def fit(points):
    cam = np.array([p["cam"] for p in points])
    joints = [p["joints"] for p in points]
    homes = [p["home"] for p in points]
    home = {n: float(np.mean([h[n] for h in homes])) for n in homes[0]}
    calib = G.fit_calibration(cam, joints, home)
    i = calib.info
    print(f"📐 맞춤 : 점 {i['n_points']}개 | 오차 RMS {i['rms_mm']:.1f} mm | pan 방향 {calib.kin.pan_sign:+.0f}"
          f" | shoulder 축 앞쪽 {calib.kin.pan_offset:.1f} mm")
    print("   점별 오차 (mm) :", " ".join(f"{k}:{r:.1f}" for k, r in enumerate(i["residuals_mm"])))
    if i["loo_mm"]:
        print(f"   하나씩 빼고 맞췄을 때 뺀 점 오차 : 평균 {np.mean(i['loo_mm']):.1f} / 최대 {max(i['loo_mm']):.1f} mm"
              "  ← 처음 보는 위치에서 예상되는 오차")
    return calib


def level(calib, points, vision, camera, arm):
    """초기 자세에서 바닥 평면 (depth RANSAC) 을 재서 보정의 기울기를 바로잡음 → 새 보정 또는 None"""
    import heightmap as H
    M.wait_still(arm, timeout=2.0)
    joints = M.read_avg(arm, n=10)
    depth = vision.latest()[1]
    if joints is None or depth is None:
        return None
    P_c, _ = H.cam_points(depth, camera, 3)
    n_cam, ratio = G.fit_plane(P_c)
    if ratio < 0.3:
        print(f"⚠️ 바닥 평면이 화면의 {ratio * 100:.0f}% 뿐 → 기울기 보정 안 함 (바닥이 넓게 보이게)")
        return None
    new, angle = G.level_calibration(calib, n_cam, joints, points)
    print(f"📏 바닥 수평 맞춤 : {angle:.1f}° 고침 (바닥 {ratio * 100:.0f}%) | 점 오차 RMS {calib.info['rms_mm']:.1f} → {new.info['rms_mm']:.1f} mm")
    return new


def start_pose(arm, kin, calib, tgt, home_read, home):
    """조종을 시작할 자세 (그리퍼 수직, 닫힘) : 보정이 있으면 물체 예상 위치 위, 없으면 초기 자세 앞쪽 높은 곳"""
    ref = dict(home)
    if calib is not None:
        P = calib.cam_to_base(tgt["xyz"], home_read)
        j = calib.kin.ik(P + [0.0, 0.0, START_ABOVE], G.VERTICAL, ref)
        if j is not None and G.in_limits(arm, j):
            print(f"   예상 위치 {np.round(P, 1).tolist()} mm 위 {START_ABOVE:.0f}mm 에서 시작")
            return j
    p = kin.tip(home)
    for z in np.arange(START_Z, 39.0, -10.0):                # 닿는 가장 높은 곳
        j = kin.ik([p[0], p[1], z], G.VERTICAL, ref)
        if j is not None and G.in_limits(arm, j):
            print(f"   보정 전이라 초기 자세 앞쪽 높이 {z:.0f}mm 에서 시작")
            return j
    return None


if __name__ == "__main__":
    camera = A.D405Thread()
    streamer = A.Streamer(A.PORT)
    arm = A.Arm()
    vision = A.Vision(camera, arm)
    monitor = A.Monitor(camera, streamer, arm, vision)
    print(f"브라우저에서 http://<Orin IP>:{A.PORT} 로 확인 (Ctrl+C로 종료)")

    home = A.load_home(arm)
    calib = G.Calibration.load()                            # 이전 보정 (있으면 시작 위치 잡는 데만 씀)
    kin = calib.kin if calib is not None else G.Kinematics()
    points = load_points(home)
    if points:
        print(f"이전에 찍은 점 {len(points)}개를 이어서 씀 (새로 시작하려면 [x] 로 지우거나 {G.POINTS_FILE.name} 삭제)")

    moved = False
    try:
        arm.setup()
        moved = True
        arm.set_torque_limit(A.ARM_TORQUE)
        for s in range(int(A.START_DELAY), 0, -1):
            monitor.state = f"HOME in {s}s"
            print(f"  {s}초 뒤 초기 자세로 이동 … (팔 주변 비우기, 멈추려면 Ctrl+C)")
            time.sleep(1.0)
        A.go_home(arm, home)
        teleop = M.Teleop(arm, kin, monitor, z_min=0.0)

        with M.Keys() as keys:
            while True:
                k = keys.wait(" fxuq", arm, monitor,
                              f"CALIB {len(points)} pts - [space] new [f] fit [x] undo [u] drop worst [q] quit")
                if k == "q":
                    break
                if k == "x":
                    if points:
                        points.pop()
                        save_points(points)
                    print(f"마지막 점 지움 → {len(points)}개")
                    continue
                if k in "fu":
                    if len(points) < MIN_FIT:
                        print(f"점이 {len(points)}개 → 최소 {MIN_FIT}개 (권장 8~10개)")
                        continue
                    new = fit(points)
                    if k == "f":                                # 바닥이 수평이 되게 기울기만 바로잡음
                        new = level(new, points, vision, camera, arm) or new
                    if k == "u":
                        worst = int(np.argmax(new.info["residuals_mm"]))
                        print(f"오차가 가장 큰 점 {worst}번 ({new.info['residuals_mm'][worst]:.1f} mm) 지움")
                        points.pop(worst)
                        save_points(points)
                        continue
                    if keys.wait("yn", arm, monitor, "SAVE? [y]/[n]") == "y":
                        new.save(extra={"home_cmd": {n: round(v, 3) for n, v in home.items()}})
                        calib, kin = new, new.kin
                        teleop.kin = kin
                        print(f"💾 저장 : {G.CALIB_FILE}")
                    continue

                # ---------- 새 점 ----------
                monitor.state = "MEASURE"
                M.wait_still(arm, timeout=2.0)
                home_read = M.read_avg(arm, n=10)
                tgt = M.measure_target(vision, n=MEASURE_N, min_depth=MIN_OBJ_DEPTH)
                if tgt is None or home_read is None:
                    print(f"✖ 물체를 못 잼 (안 보이거나 깊이 없음. 카메라에서 {MIN_OBJ_DEPTH:.0f}mm 보다 가까운 건 무시)")
                    continue
                print(f"📷 cls{tgt['cls']} {tgt['conf']:.2f} | 화면 {np.round(tgt['center']).astype(int).tolist()} px"
                      f" | 깊이 {tgt['depth']:.0f}mm | 카메라 좌표 {np.round(tgt['xyz'], 1).tolist()} mm")
                if tgt["n_valid"] > 1:
                    print(f"✖ 물체가 {tgt['n_valid']}개 보임 → 하나만 남기고 다시 [space] (어느 물체를 찍을지 헷갈림)")
                    continue
                if points and np.linalg.norm(tgt["xyz"] - np.array(points[-1]["cam"])) < SAME_SPOT_MM:
                    print(f"✖ 직전 점과 같은 자리 ({SAME_SPOT_MM:.0f}mm 안) → 물체를 옮긴 뒤 다시 [space]")
                    continue

                start = start_pose(arm, kin, calib, tgt, home_read, home)
                if start is None:
                    print("✖ 조종 시작 자세를 못 구함")
                    continue
                monitor.state = "MOVING"
                if not M.safe_move(arm, kin, start, min_z=min(60.0, kin.tip(start)[2] - 10.0)):
                    A.go_home(arm, home)
                    continue
                arm.set_torque_limit(A.ALIGN_TORQUE)                # 닿을 때 세게 누르지 않게
                key = teleop.run(keys, "CALIB TOUCH")
                arm.set_torque_limit(A.ARM_TORQUE)
                keep = key == "\n"
                if keep:
                    M.wait_still(arm, timeout=2.0)
                    joints = M.read_avg(arm, n=10)
                    tip = kin.tip(joints)
                    if len(points) >= MIN_FIT:                  # 지금까지 점들로 맞춘 보정이 예상한 위치와 비교
                        pre = fit(points)
                        err = float(np.linalg.norm(pre.cam_to_base(tgt["xyz"], home_read) - pre.kin.tip(joints)))
                        if err > CHECK_MM:
                            print(f"⚠️ 이 점은 지금까지 보정의 예상과 {err:.0f}mm 다름 (잘못 찍었거나 다른 물체를 잼)")
                            keep = keys.wait("yn", arm, monitor, "KEEP THIS POINT? [y]/[n]") == "y"
                if keep:
                    points.append({"cam": r3(tgt["xyz"]), "uv": r3(tgt["center"]), "depth": round(tgt["depth"], 2),
                                   "cls": tgt["cls"], "joints": {n: round(v, 3) for n, v in joints.items()},
                                   "cmd": {n: round(v, 3) for n, v in arm.goal.items()},
                                   "home": {n: round(v, 3) for n, v in home_read.items()},
                                   "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                    save_points(points)
                    print(f"✅ {len(points)}번째 점 | 그리퍼 끝 (지금 보정 기준) {np.round(tip, 1).tolist()} mm")
                else:
                    print("이 점은 버림")
                M.go_home_safe(arm, kin, home, up_mm=50.0)
                if len(points) >= MIN_FIT:
                    fit(points)                                 # 점이 늘 때마다 오차 확인 (저장은 [f])
                print("👉 물체를 다른 곳 (높이도 다르게) 으로 옮긴 뒤 [space]")
    except KeyboardInterrupt:
        print("\n⏹ 멈춤 (Ctrl+C)")
    finally:
        if moved and arm.goal is not None:
            arm.hold()
        monitor.stop()
        vision.stop()
        arm.close()
        camera.stop()
        streamer.close()
