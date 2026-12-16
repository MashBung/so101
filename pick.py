# =====================================================================
# pick.py : 맨 위 물체를 정중앙에 (center.py) → 계산으로 집기 자세를 실시간 표시 → [g] 집기 → 다시 놓기 (또는 클래스 자리) → 기록
#   집기 계산 : grasp_calc.py — 집는 법은 키보드 시연 (demo_data/, demo.py) 에서 비슷한 시연의 값. 시연이 없는 클래스는 안 집음
#              공통 설정 = pick_config.json (고치면 다음 계산부터 바로 적용)
#   웹 (http://<Orin IP>:8000) : 노랑 = 고정 손가락, 하늘 = 움직이는 손가락 (벌린 자리), 보라 화살표 = 닫는 방향, 아래 글자 = 계산 값
#
#   실행 (Orin Nano) : cd ~/so101_last && python3 pick.py                       → 보통 (클래스·깊이 계산 켬)
#                      python3 pick.py --tag standing                           → 기록에 조건 이름 (lying / standing / stacked / side ...)
#                      python3 pick.py --mode fixed_depth                       → 비교 실험 : 깊이를 늘 같게 (fixed_depth_mm)
#                      python3 pick.py --mode swap_class                        → 비교 실험 : 클래스 설정을 서로 바꿔서
#                      python3 pick.py --auto                                   → 가운데 맞춘 뒤 계획이 안정되면 바로 집음 ([g] 안 눌러도)
#                      python3 pick.py --place zone                             → 집은 자리 대신 클래스 자리 (drop_xyz) 에 놓음 — 좌표를 먼저 확인할 것
#   키 (초기 자세) : [space] 맨 위 물체 집기 시작  [q] 끝
#   키 (가운데)    : [g] 집기  [v] 1cm 위 확인 (닫지 않음 : 손가락이 물체 양옆 1cm 위에 오는지 눈으로)  [c] 다시 가운데 맞추기
#                    [d] 지금 자리에서 바로 키보드 시연 (계획이 없을 때 = 그 클래스 시연이 없을 때 등)
#   키 (실패 뒤)   : [d] 키보드로 정답 시연 (정중앙부터 다시 → demo.py 와 같은 조종 → demo_data 에 저장, 다음 계획부터 반영)  [n] 넘어감
#                    [h] 초기 자세로 (이번 건 기록 안 함)  [q] 끝
#   기록 : pick_data/log.jsonl (한 번 = 한 줄) + pick_data/images/{번호}_view.jpg / _plan.jpg / _depth.png
#   정리 : python3 pick_report.py  → 클래스·조건·모드별 성공률 표 + 높이-깊이 그래프
#   ⚠️ 서보 통신은 메인 스레드에서만.  멈춤 : Ctrl+C (토크 켜진 채 그 자리에 멈춤)
# =====================================================================
import argparse
import json
import time

import cv2
import numpy as np

import auto as A
import center as C
import demo as D
import demo_db as DB
import geometry as G
import grasp_calc as GC
import motion as M

DATA_DIR = A.ROOT / "pick_data"
PLAN_HZ = 6.0                    # 가운데에서 집기 계산 횟수 (초당)
HOVER_MM = 10.0                  # [v] 확인 : 집는 자리보다 이만큼 위
AUTO_STABLE = 3                  # --auto : 계획이 이만큼 연속으로 되면 집음


class PickMonitor(C.CenterMonitor):
    """center.py 화면 + 집기 계획 그림"""
    ov = None

    def draw_color(self, img, objects):
        img = super().draw_color(img, objects)
        return GC.draw_overlay(img, self.ov)


def next_id():
    ids = [int(p.stem.split("_")[0]) for p in (DATA_DIR / "images").glob("*_view.jpg")]
    return max(ids, default=0) + 1


def r(v, nd=2):
    return None if v is None else [round(float(x), nd) for x in v]


def plan_now(arm, vision, calib, cam, cfg, mode, ref, n_joint=3):
    """지금 프레임으로 관찰 + 계획 → (t, plan, ov, frame).  물체가 없으면 t = None"""
    joints = M.read_avg(arm, n=n_joint)
    color, depth, objects, seq = vision.latest()
    if joints is None or color is None:
        return None, None, None, None
    k = GC.pick_target(objects, cam)
    if k is None:
        return None, None, {"lines": ["no object near center"], "ok": False}, (color, depth, objects, joints)
    t = GC.observe(depth, objects, joints, calib, cam, k)
    if t is None:
        return None, None, {"lines": ["object depth ?"], "ok": False}, (color, depth, objects, joints)
    p = GC.make_plan(t, calib, arm, ref, cfg, mode)
    return t, p, GC.overlay(p, t, calib, joints, cam), (color, depth, objects, joints)


def hover_check(arm, calib, p, t, keys, monitor):
    """[v] 집기 전 자세 → 집는 자리 HOVER_MM 위 (그리퍼 벌린 채, 닫지 않음) → 아무 키 → 관찰 자세로 돌아옴"""
    kin = calib.kin
    view = dict(arm.goal)
    j = kin.ik(p["tip"] + [0.0, 0.0, HOVER_MM], p["pitch"], p["grasp"])
    if j is None or not G.in_limits(arm, j):
        print("   ✖ 1cm 위 자세를 못 구함")
        return
    arm.set_torque_limit(A.ARM_TORQUE)
    if not M.safe_move(arm, kin, p["pre"], min(kin.tip(p["pre"])[2] - 5.0, t["top_z"] + 25.0)):
        return
    M.move(arm, j, M.SLOW_SPEED)
    M.wait_still(arm, timeout=2.0)
    print(f"   👀 손가락이 물체 양옆 {HOVER_MM:.0f}mm 위에 있어야 함 (노랑 = 고정 손가락 쪽). 어긋나면 pick_config.json 의 cam_offset_mm 로 보정"
          f" → 아무 키나 누르면 돌아감")
    keys.wait("abcdefghijklmnopqrstuvwxyz \n", arm, monitor, "HOVER CHECK - any key to return")
    M.move(arm, p["pre"], M.SLOW_SPEED)
    M.safe_move(arm, kin, view, t["top_z"] + 25.0)
    M.wait_still(arm, timeout=2.0)


def save_attempt(rec, frame, ov, t):
    (DATA_DIR / "images").mkdir(parents=True, exist_ok=True)
    i = next_id()
    color, depth, objects, _ = frame
    stem = f"{i:04d}"
    cv2.imwrite(str(DATA_DIR / "images" / f"{stem}_view.jpg"), color, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(DATA_DIR / "images" / f"{stem}_plan.jpg"), GC.draw_overlay(color.copy(), ov), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(DATA_DIR / "images" / f"{stem}_depth.png"), np.clip(np.round(depth * 10), 0, 65535).astype(np.uint16))
    if t is not None:
        np.savez_compressed(DATA_DIR / "images" / f"{stem}_crop.npz", height=t["crop"].height, tmask=t["tmask"],
                            tmask_top=t["tmask_top"], omask=t["omask"])
    rec["id"] = i
    with open(DATA_DIR / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return i


def link_answer(pick_id, demo_id):
    """실패한 시도 기록 (pick_data/log.jsonl 의 그 줄) 에 정답 시연 번호를 넣음"""
    f = DATA_DIR / "log.jsonl"
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    for rec in rows:
        if rec.get("id") == pick_id:
            rec["answer_demo"] = demo_id
    f.write_text("".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in rows), encoding="utf-8")


def attempt_record(args, t, p, center_res, res, placed, cfg_snapshot=None):
    cfg_snapshot = cfg_snapshot or {}
    gp = p["params"]
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode, "tag": args.tag,
        "cls": t["cls"], "conf": round(t["conf"], 3), "cfg_class": gp["cfg_class"], "cfg_name": gp["cfg_name"],
        "height": round(float(t["height"]), 2), "top_z": round(float(t["top_z"]), 2), "support_z": round(float(t["support_z"]), 2),
        "stacked": bool(t["stacked"]), "tilt": round(float(t["tilt"]), 1), "short": round(t["short"], 1), "long": round(t["long"], 1),
        "center_xy": r(t["center"][:2]), "psi0": round(t["psi0"], 1),
        "below": round(gp["below"], 2), "z": round(gp["z"], 2), "along": round(gp["along"], 2), "perp": gp["perp"],
        "open": gp["open"], "phi": round(p["phi"], 1), "pitch": p["pitch"], "roll": round(p["roll"], 2), "dyaw": p["dyaw"],
        "margin": None if not np.isfinite(p["margin"]) else round(p["margin"], 1), "tip": r(p["tip"]),
        "z_moving": round(p["z_moving"], 2), "side_name": p["side_name"], "d3z": round(p["d3z"], 3), "tip_z_offset": cfg_snapshot.get("tip_z_offset_mm"), "cam_offset": cfg_snapshot.get("cam_offset_mm"),
        "grasp": {n: round(v, 3) for n, v in p["grasp"].items()}, "pre": {n: round(v, 3) for n, v in p["pre"].items()},
        "db": gp.get("db"), "pitch_demo": round(gp.get("pitch_demo", 0.0), 1), "axis": p.get("axis"),
        "center_a_err": center_res.get("a_err_mm") if center_res else None,
        "center_final": (center_res or {}).get("final", {}).get("lateral_mm"),
        "success": bool(res["success"]), "result": res["result"], "grip_at": res["grip_at"], "tip_actual": res.get("tip_actual"),
        "placed": placed,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="normal", choices=["normal", "fixed_depth", "swap_class"])
    ap.add_argument("--tag", default="", help="기록에 남길 조건 이름 (lying / standing / stacked ...)")
    ap.add_argument("--auto", action="store_true", help="가운데 맞춘 뒤 계획이 안정되면 바로 집음")
    ap.add_argument("--place", default="back", choices=["zone", "back"], help="back = 집은 자리 (기본, 반복 실험용), zone = 클래스 자리 (pick_config.json drop_xyz 를 먼저 확인)")
    ap.add_argument("--dist", type=float, default=C.VIEW_DIST)
    args = ap.parse_args()

    calib = G.Calibration.load()
    if calib is None:
        raise SystemExit(f"보정 파일 {G.CALIB_FILE} 이 없음")
    cfg = GC.load_config()
    camera = A.D405Thread()
    streamer = A.Streamer(A.PORT)
    arm = A.Arm()
    vision = A.Vision(camera, arm)
    monitor = PickMonitor(camera, streamer, arm, vision)
    print(f"브라우저에서 http://<Orin IP>:{A.PORT} 로 확인 (Ctrl+C로 종료)")
    print(f"모드 {args.mode} | 조건 '{args.tag}' | 놓기 {args.place} | 설정표 {GC.CONFIG_FILE}")
    n_demo = DB.counts()
    for c, v in cfg["classes"].items():
        print(f"   cls{c} {v['name']}: 성공 시연 {n_demo.get(int(c), 0)}개 (demo_data) | 놓는 곳 {v['drop_xyz']}")
    if not n_demo:
        print("⚠️ 시연이 하나도 없음 → 먼저 python3 demo.py 로 시연을 모을 것")

    home = A.load_home(arm)
    pitch_v, tilt = C.vertical_pitch(calib, home)
    stats = {"try": 0, "ok": 0, "demo": 0}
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
                monitor.ov = None
                k = keys.wait(" q", arm, monitor, f"HOME - ok {stats['ok']}/{stats['try']} - [space] pick / [q] quit")
                if k == "q":
                    break
                # ---------- 1) 정중앙 ----------
                cres = C.center_on_target(arm, calib, vision, monitor, home, camera, pitch_v, args.dist)
                C.report(cres)
                C.log_result(cres)
                if not cres["steps"]:
                    if not np.allclose([arm.goal[n] for n in G.MOVE_JOINTS], [home[n] for n in G.MOVE_JOINTS], atol=0.5):
                        M.go_home_safe(arm, calib.kin, home)
                    continue
                # ---------- 2) 실시간 집기 계획 ----------
                ref = C.view_ref(home, pitch_v)                 # roll = 초기 자세 값 기준
                stable, last_t, go, p, t = 0, 0.0, None, None, None
                while go is None:
                    key = keys.get()
                    if key in ("h", "q"):
                        go = key
                        break
                    if key == "c":
                        cres = C.recenter_here(arm, calib, vision, monitor, camera, home, pitch_v, cres)
                        C.report(cres)
                        continue
                    if key == "d":                              # 지금 정중앙 자세에서 바로 키보드 시연 (계획이 없을 때 등)
                        monitor.ov = None
                        di = D.one_demo(arm, calib, vision, monitor, camera, home, pitch_v, keys, args.tag, args.dist,
                                        cres=cres, extra={"source": "pick_live", "mode": args.mode})
                        stats["demo"] += int(di is not None)
                        go = "demo"                             # one_demo 가 초기 자세로 돌려놓음
                        break
                    if key == "v":
                        if p is not None and p["ok"]:
                            hover_check(arm, calib, p, t, keys, monitor)
                        else:
                            print("   ✖ 지금은 계획이 없음")
                        continue
                    if time.time() - last_t < 1.0 / PLAN_HZ:
                        time.sleep(0.02)
                        continue
                    last_t = time.time()
                    cfg = GC.load_config()                      # 설정표를 고치면 바로 적용
                    t, p, ov, frame = plan_now(arm, vision, calib, camera, cfg, args.mode, ref)
                    monitor.ov = ov
                    ok = p is not None and p["ok"]
                    monitor.state = ("PLAN OK - [g] grasp [v] hover" if ok else "NO PLAN") + " / [d] demo / [c] recenter / [h] home / [q] quit"
                    stable = stable + 1 if ok else 0
                    if ok and (key == "g" or (args.auto and stable >= AUTO_STABLE)):
                        go = "g"
                    elif key == "g":
                        print(f"   ✖ 지금은 집을 수 없음 : {p['why'] if p else (ov or {}).get('lines')}")
                if go == "demo":
                    continue
                if go != "g":
                    monitor.ov = None
                    M.go_home_safe(arm, calib.kin, home)
                    if go == "q":
                        break
                    continue
                # ---------- 3) 실행 → 놓기 → 기록 ----------
                gp = p["params"]
                print(f"🤖 cls{t['cls']} ({gp['cfg_name']}) 높이 {t['height']:.1f}mm{' 쌓임' if t['stacked'] else ''} | "
                      f"깊이 윗면 {-gp['below']:+.1f}mm | 고정 손가락 +{gp['along']:.1f}mm | 방향 {p['phi']:.0f}° "
                      f"기울기 {p['pitch']:.0f}° | 모드 {args.mode}")
                monitor.state = "GRASPING"
                res = GC.execute(arm, calib, p, t)
                placed = None
                if res["success"]:
                    monitor.state = "PLACING"
                    if args.place == "zone":
                        _, c = GC.class_cfg(cfg, t["cls"])          # 놓는 곳은 늘 진짜 클래스 자리
                        placed = GC.place(arm, calib, c["drop_xyz"], gp["open"], min(t["top_z"] + 30.0, c["drop_xyz"][2] - 15.0))
                    else:
                        down = dict(p["grasp"])
                        down["gripper"] = res["grip_hold"]
                        M.move(arm, down, M.SLOW_SPEED)
                        M.release_gripper(arm, gp["open"])
                        M.raise_tip(arm, calib.kin, 40.0)
                        placed = "back"
                else:
                    M.release_gripper(arm, gp["open"])
                    M.raise_tip(arm, calib.kin, 30.0)
                stats["try"] += 1
                stats["ok"] += int(res["success"])
                i = save_attempt(attempt_record(args, t, p, cres, res, placed, cfg), frame, ov, t)
                print(f"{'✊ 성공' if res['success'] else '✖ 실패'} ({res['result']}, 그리퍼 {res['grip_at']}) | 기록 {i}번"
                      f" | 누적 {stats['ok']}/{stats['try']}")
                monitor.ov = None
                M.go_home_safe(arm, calib.kin, home)
                if not res["success"]:
                    # 실패 → 사람이 키보드로 정답 시연 (물체가 움직였을 수 있으니 정중앙부터 다시) → demo_data 에 저장 → 다음 계획부터 반영
                    k = keys.wait("dn", arm, monitor, "FAILED - [d] keyboard demo (answer) / [n] next")
                    if k == "d":
                        di = D.one_demo(arm, calib, vision, monitor, camera, home, pitch_v, keys, args.tag, args.dist,
                                        extra={"source": "pick_fail", "pick_id": i, "mode": args.mode,
                                               "failed_plan": {"along": round(gp["along"], 2), "below": round(gp["below"], 2),
                                                               "pitch": p["pitch"], "phi": round(p["phi"], 1), "result": res["result"]}})
                        stats["demo"] += int(di is not None)
                        if di is not None:
                            link_answer(i, di)
                print()
    except KeyboardInterrupt:
        print("\n⏹ 멈춤 (Ctrl+C)")
    finally:
        print(f"===== 성공 {stats['ok']} / 시도 {stats['try']} | 정답 시연 {stats['demo']} (기록 : {DATA_DIR / 'log.jsonl'}) =====")
        if moved and arm.goal is not None:
            arm.hold()
        monitor.stop()
        vision.stop()
        arm.close()
        camera.stop()
        streamer.close()
