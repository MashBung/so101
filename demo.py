# =====================================================================
# demo.py : 키보드 시연으로 집기 데이터 모으기 (새 데이터 → demo_data/.  pick.py 는 이 데이터만 씀)
#   [space] 1) 맨 위 물체를 정중앙에 (center.py : 카메라 수직, 150mm)
#           2) 관찰 : 사진·depth + 물체 값 (클래스·높이·받침면·쌓임·기울기·짧은 축·폭)
#           3) 시작 자세 : 물체 중심 위 40mm, 기울기 70°, 닫는 축 = 윗면 짧은 축 (roll 은 지금과 가까운 쪽), 그리퍼 30° 벌림
#           4) 키보드로 '가장 잘 잡힐 자세' 까지 조종 → Enter   (고정 손가락 = FK 끝 / 기울기·roll·벌림 모두 바꿔도 됨)
#           5) 집기 시험 : 닫기 → 40mm 들기 → 그리퍼 각도로 판단
#           6) [y] 저장  [r] 내려놓고 다시 조종 (물체가 안 움직였을 때만)  [x] 버림   → 어느 경우든 제자리에 내려놓고 초기 자세로
#   라벨 : 물체 기준 집기 값 (along·perp·깊이/높이·기울기·닫는 축·손가락 쪽·벌림) + 정중앙 자세 그리퍼 기준 상대 위치 (3번 방법) + 관절 전부
#
#   실행 (Orin Nano) : cd ~/so101_last && python3 demo.py --tag lying       웹 : http://<Orin IP>:8000
#                      상황 이름 예 : lying (눕힘) / standing (세움) / stacked (두 개 쌓임) / leaning (걸침)
#   키 (조종 중) : W/S 앞뒤 A/D 좌우 R/F 위아래 Q/E roll T/G 기울기 O/C 그리퍼 1/2/3 크기 | Enter 집기 시험 / Esc 취소
#   요약 : python3 demo_db.py
#   ⚠️ 같은 상황에서는 같은 요령으로 잡을 것 (집는 깊이·고정 손가락 위치는 특히).  서보 통신은 메인 스레드에서만
# =====================================================================
import argparse
import json
import time

import cv2
import numpy as np

import auto as A
import center as C
import demo_db as DB
import geometry as G
import grasp_calc as GC
import motion as M

DEMO_DIR = DB.DEMO_DIR
START_UP = (40.0, 50.0, 30.0)    # 시작 자세 : 물체 윗면 위 높이 (mm) — 닿는 첫 값
START_PITCH = (70.0, 80.0, 90.0) # 시작 자세 기울기 — 닿는 첫 값
START_OPEN = 30.0                # 시작 그리퍼 벌림 (°)


def next_id():
    ids = [int(p.stem) for p in (DEMO_DIR / "labels").glob("*.json")]
    return max(ids, default=0) + 1


def r(v, nd=2):
    return [round(float(x), nd) for x in v]


def observe_view(arm, vision, calib, cam):
    """정중앙 자세에서 새 프레임 1장 → (t, (color, depth, objects, joints)) 또는 None"""
    M.wait_still(arm, timeout=2.0)
    joints = M.read_avg(arm, n=5)
    color, depth, objects, _ = vision.read(vision.latest()[3])
    if joints is None or color is None:
        return None
    k = GC.pick_target(objects, cam)
    if k is None:
        return None
    t = GC.observe(depth, objects, joints, calib, cam, k)
    return None if t is None else (t, (color.copy(), depth.copy(), objects, joints))


def start_pose(arm, calib, t, ref):
    """물체 중심 위, 닫는 축 = 윗면 짧은 축 (roll 은 ref 와 가까운 쪽) → (관절, 기울기, 높이) 또는 None"""
    kin = calib.kin
    lo, hi = arm.limits("gripper")
    base = dict(ref)
    base["gripper"] = float(np.clip(START_OPEN, lo, hi))
    cx, cy = t["center"][:2]
    for pitch in START_PITCH:
        for up in START_UP:
            j = kin.ik([cx, cy, t["top_z"] + up], pitch, base)
            if j is None or not G.in_limits(arm, j, G.MOVE_JOINTS):
                continue
            j["wrist_roll"], _ = G.roll_for_yaw(calib, j, t["psi0"], arm)
            if G.in_limits(arm, j):
                return j, pitch, up
    return None


def grasp_in_object(calib, t, j):
    """집기 자세 (관절) → 물체 기준 값 (demo_db 가 씀)"""
    kin = calib.kin
    tip = kin.tip(j)
    phi = G.closing_dir_deg(calib, j)
    a = np.radians(phi)
    d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    rel = tip[:2] - t["center"][:2]
    below = float(t["top_z"] - tip[2])
    d3 = G._closing_dirs(calib, j, [j["wrist_roll"]])[:, 0]
    return {"phi": round(phi, 2), "along": round(float(rel @ d), 2), "perp": round(float(rel @ n), 2),
            "below": round(below, 2), "below_frac": round(below / max(float(t["height"]), 3.0), 4),
            "above_support": round(float(tip[2] - t["support_z"]), 2), "pitch": round(A.pitch_of(j), 2),
            "roll": round(j["wrist_roll"], 2), "open": round(j["gripper"], 2),
            "axis_rel": round(float(G.wrap90(phi - t["psi0"])), 2),
            "side_name": "moving_lower" if d3[2] > 0.05 else ("moving_higher" if d3[2] < -0.05 else "level"),
            "d3z": round(float(d3[2]), 3), "tip": r(tip)}


def grasp_rel_view(calib, view, grasp):
    """3번 방법 : 집기 그리퍼 위치를 정중앙 자세 그리퍼의 좌표계로 (FK 만 씀, 카메라 보정 안 씀)
    열 = [그리퍼가 향하는 방향, 왼쪽, 그리퍼 위]"""
    Rv, pv = calib.kin.frame(view)
    _, pg = calib.kin.frame(grasp)
    return {"p": r(Rv.T @ (pg - pv)), "d_pitch": round(A.pitch_of(grasp) - A.pitch_of(view), 2),
            "d_pan": round(grasp["shoulder_pan"] - view["shoulder_pan"], 2),
            "d_roll": round(grasp["wrist_roll"] - view["wrist_roll"], 2), "open": round(grasp["gripper"], 2)}


def place_back(arm, kin, grasp_cmd, grip_hold, open_deg):
    """들고 있는 (또는 빈) 그리퍼를 집었던 높이로 내려서 벌린 뒤 위로"""
    down = dict(grasp_cmd)
    down["gripper"] = grip_hold
    M.move(arm, down, M.SLOW_SPEED)
    M.release_gripper(arm, open_deg)
    M.raise_tip(arm, kin, 40.0)


def save(args, t, frame, cres, start, grasp_cmd, grasp_read, res, calib, names, extra=None):
    for d in ("labels", "images"):
        (DEMO_DIR / d).mkdir(parents=True, exist_ok=True)
    i = next_id()
    color, depth, objects, view_read = frame
    stem = f"{i:04d}"
    cv2.imwrite(str(DEMO_DIR / "images" / f"{stem}_view.jpg"), color, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(DEMO_DIR / "images" / f"{stem}_depth.png"), np.clip(np.round(depth * 10), 0, 65535).astype(np.uint16))
    cv2.imwrite(str(DEMO_DIR / "images" / f"{stem}_mask.png"), objects[t["k"]]["mask"].astype(np.uint8) * 255)
    np.savez_compressed(DEMO_DIR / "images" / f"{stem}_crop.npz", height=t["crop"].height, tmask=t["tmask"],
                        tmask_top=t["tmask_top"], omask=t["omask"])
    label = {
        "id": i, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag, "cls": t["cls"], "conf": round(t["conf"], 3),
        "success": bool(res["success"]), "result": res["result"], "grip_at": res["grip_at"], "grip_hold": res["grip_hold"],
        "obs": {"height": round(float(t["height"]), 2), "top_z": round(float(t["top_z"]), 2), "support_z": round(float(t["support_z"]), 2),
                "stacked": bool(t["stacked"]), "tilt": round(float(t["tilt"]), 2), "short": round(t["short"], 2),
                "long": round(t["long"], 2), "psi0": round(t["psi0"], 2), "center": r(t["center"])},
        "grasp_obj": grasp_in_object(calib, t, grasp_cmd),
        "grasp_rel_view": grasp_rel_view(calib, view_read, grasp_cmd),
        "start": start, "center": {"a_err_mm": cres.get("a_err_mm"), "final_mm": (cres.get("final") or {}).get("lateral_mm")},
        "view_read": {n: round(view_read[n], 3) for n in names},
        "grasp_cmd": {n: round(grasp_cmd[n], 3) for n in names},
        "grasp_read": None if grasp_read is None else {n: round(grasp_read[n], 3) for n in names},
        "images": {"view": f"{stem}_view.jpg", "depth": f"{stem}_depth.png", "mask": f"{stem}_mask.png", "crop": f"{stem}_crop.npz"},
        "source": "demo",
    }
    label.update(extra or {})
    (DEMO_DIR / "labels" / f"{stem}.json").write_text(json.dumps(label, ensure_ascii=False, indent=1) + "\n")
    return i, label


def one_demo(arm, calib, vision, monitor, camera, home, pitch_v, keys, tag, dist=C.VIEW_DIST, cres=None, extra=None):
    """시연 한 번 : (cres 가 없으면) 정중앙 → 관찰 → 시작 자세 → 키보드 조종 → 집기 시험 → [y]/[r]/[x] → 제자리에 놓기 → 초기 자세
    cres 를 주면 지금 정중앙 자세에서 바로 시작 (pick.py 가 가운데 맞춘 상태에서 부를 때).  → 저장한 시연 번호 또는 None"""
    kin = calib.kin
    args = type("Args", (), {"tag": tag})()
    if cres is None:
        cres = C.center_on_target(arm, calib, vision, monitor, home, camera, pitch_v, dist)
        C.report(cres)
        C.log_result(cres)
        if not cres["steps"]:
            if not np.allclose([arm.goal[n] for n in G.MOVE_JOINTS], [home[n] for n in G.MOVE_JOINTS], atol=0.5):
                M.go_home_safe(arm, kin, home)
            return None
    obs = observe_view(arm, vision, calib, camera)
    if obs is None:
        print("✖ 정중앙에서 물체를 못 잼")
        M.go_home_safe(arm, kin, home)
        return None
    t, frame = obs
    print(f"👁 cls{t['cls']} 높이 {t['height']:.1f}mm (윗면 {t['top_z']:.0f}, 받침 {t['support_z']:.0f})"
          f"{' 쌓임' if t['stacked'] else ''} | 기울기 {t['tilt']:.0f}° | 윗면 {t['short']:.0f} x {t['long']:.0f}mm")
    sp = start_pose(arm, calib, t, C.view_ref(home, pitch_v))
    if sp is None:
        print("✖ 시작 자세를 못 구함 (팔이 닿지 않는 위치)")
        M.go_home_safe(arm, kin, home)
        return None
    j0, pitch0, up0 = sp
    monitor.state = "MOVING TO START"
    if not M.safe_move(arm, kin, j0, t["top_z"] + 25.0):
        M.go_home_safe(arm, kin, home)
        return None
    start = {"pitch": pitch0, "up": up0, "joints": {n: round(j0[n], 3) for n in arm.names}}
    saved = None
    teleop = M.Teleop(arm, kin, monitor, z_min=t["support_z"] - 3.0)
    while True:
        arm.set_torque_limit(A.ALIGN_TORQUE)                # 물체·바닥에 닿아도 세게 누르지 않게
        key = teleop.run(keys, f"DEMO cls{t['cls']} {tag}")
        arm.set_torque_limit(A.ARM_TORQUE)
        if key == "\x1b":
            print("취소")
            break
        M.wait_still(arm, timeout=2.0, min_sec=0.3)
        grasp_cmd, grasp_read = dict(arm.goal), M.read_avg(arm)
        monitor.state = "GRASP TEST"
        res = GC.grip_test(arm, kin)
        ok = res["success"]
        g = grasp_in_object(calib, t, grasp_cmd)
        print(f"{'✊ 잡음' if ok else '✖ 못 잡음'} ({res['result']}, 그리퍼 {res['grip_at']:.1f}°) | 고정 손가락 {g['along']:+.1f}mm (옆 {g['perp']:+.1f})"
              f" | 깊이 {-g['below']:+.1f}mm (높이의 {g['below_frac']:.2f}) | 기울기 {g['pitch']:.0f}° | {g['side_name']}")
        k2 = keys.wait("yrx", arm, monitor, f"GRASP {'OK' if ok else 'FAIL'} - [y] save / [r] retry / [x] discard")
        place_back(arm, kin, grasp_cmd, res["grip_hold"], grasp_cmd["gripper"])
        if k2 == "r":
            print("다시 조종 (물체가 움직였으면 [x] 로 버릴 것)")
            continue
        if k2 == "y":
            saved, _ = save(args, t, frame, cres, start, grasp_cmd, grasp_read, res, calib, arm.names, extra)
            print(f"💾 시연 {saved}번 저장 ({'성공' if ok else '실패'} 시연) | 전체 성공 시연 {DB.counts()}")
        else:
            print("버림")
        break
    M.go_home_safe(arm, kin, home)
    return saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="상황 이름 (lying / standing / stacked / leaning ...)")
    ap.add_argument("--dist", type=float, default=C.VIEW_DIST)
    args = ap.parse_args()

    calib = G.Calibration.load()
    if calib is None:
        raise SystemExit(f"보정 파일 {G.CALIB_FILE} 이 없음")
    camera = A.D405Thread()
    streamer = A.Streamer(A.PORT)
    arm = A.Arm()
    vision = A.Vision(camera, arm)
    monitor = C.CenterMonitor(camera, streamer, arm, vision)
    print(f"브라우저에서 http://<Orin IP>:{A.PORT} 로 확인 (Ctrl+C로 종료) | 상황 '{args.tag}' | 저장 {DEMO_DIR}")
    print(f"지금까지 성공 시연 : {DB.counts()}")

    home = A.load_home(arm)
    pitch_v, _ = C.vertical_pitch(calib, home)
    stats = {"saved": 0, "ok": 0}
    moved = False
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
        with M.Keys() as keys:
            while True:
                k = keys.wait(" q", arm, monitor, f"HOME - saved {stats['saved']} (ok {stats['ok']}) '{args.tag}' - [space] demo / [q] quit")
                if k == "q":
                    break
                i = one_demo(arm, calib, vision, monitor, camera, home, pitch_v, keys, args.tag, args.dist)
                if i is not None:
                    stats["saved"] += 1
                    stats["ok"] += int(bool(DB.load(success_only=False)[-1].get("success")))
    except KeyboardInterrupt:
        print("\n⏹ 멈춤 (Ctrl+C)")
    finally:
        print(f"===== 저장 {stats['saved']} (성공 {stats['ok']}) : {DEMO_DIR} =====")
        if moved and arm.goal is not None:
            arm.hold()
        monitor.stop()
        vision.stop()
        arm.close()
        camera.stop()
        streamer.close()
