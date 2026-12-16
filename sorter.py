# =====================================================================
# sorter.py : 자동 분류 — 맨 위 물체부터 하나씩 집어서 cls0 → 로봇 왼쪽 (+y), cls1 → 로봇 오른쪽 (-y) 에 놓음
#   분류 구역 : 로봇 받침대 바로 양옆 (cls0 왼쪽 (0, +110), cls1 오른쪽 (0, -110), 높이 70mm) → 초기 자세 카메라 화면 밖
#   한 바퀴 : 초기 자세에서 스캔 (분류 구역 안 물체·건너뛴 물체 제외, 가장 높은 것)
#             → 정중앙 (center.py, 스캔에서 잰 위치로 바로) → 시연 DB 로 집기 계획 (grasp_calc.py, 연속 2번 되면 확정)
#             → 집기 → 클래스 구역에 놓기 (pick_config.json classes.drop_xyz) → 기록 → 초기 자세
#   안전 : 같은 물체 2번 실패 → 건너뜀 (2분 동안)  /  연속 3번 실패 → 일시정지  /  서보 55℃ 이상 → 접고 45℃ 까지 식힘
#   웹 (http://<Orin IP>:8000) : 실시간 영상 + 상태 + 지금 물체·계획 + 좌/우 분류 수 + 최근 시도 (사진) + 이벤트 + 관절·온도 (보기만)
#
#   실행 (Orin Nano) : cd ~/so101_last && python3 auto.py              ← 이 파일을 실행함
#                      python3 auto.py --max 10                        ← 10개 분류하면 멈춤
#                      python3 auto.py --view                          ← 팔 명령 없이 화면만 (예전 auto.py)
#   키 (터미널, 단계 사이에 읽음) : [p] 일시정지 / 다시  [r] 건너뛴 물체 목록 지우기  [q] 초기 자세로 간 뒤 끝
#   기록 : sort_data/log.jsonl + sort_data/images/ (pick.py 와 같은 형식)
#   ⚠️ 서보 통신은 메인 스레드에서만 (웹은 arm.last·보드 값만 읽음).  멈춤 : Ctrl+C (토크 켜진 채 그 자리에 멈춤)
# =====================================================================
import collections
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import auto as A
import center as C
import demo_db as DB
import geometry as G
import grasp_calc as GC
import motion as M
import pick as P

SORT_DIR = A.ROOT / "sort_data"
DEFAULT_SORT = {
    "pick_area_y_max": 120.0,    # 집을 물체 : 로봇 좌우 |y| 가 이 안 (mm)
    "zone_radius_mm": 40.0,      # 구역 중심에서 이 거리 안의 물체 = 이미 분류됨 (집지 않음). 구역은 받침대 옆 (카메라 화면 밖) 이라 좁게
    "max_attempts": 2,           # 같은 물체 (20mm 안) 를 이만큼 실패하면 건너뜀
    "skip_seconds": 120.0,       # 건너뛴 물체를 이 시간 동안 무시
    "pause_after_fails": 3,      # 연속 실패가 이만큼이면 일시정지
    "plan_stable": 2,            # 계획이 연속 이만큼 되면 확정
    "plan_timeout": 5.0,         # 이 시간 안에 계획이 안 나오면 건너뜀 (초)
    "center_ok_mm": 6.0,         # 정중앙이 3mm 안에 못 들어와도 옆 오차가 이 안이면 그대로 집음
    "temp_park_c": 55.0,         # 서보 온도가 이 이상이면 접고 식힘
    "temp_resume_c": 45.0,       # 이 아래로 내려가면 다시 시작
    "empty_wait": 1.0,           # 물체가 없을 때 다시 스캔하는 간격 (초)
}
STATE_COLOR = {"HOME": "#4c8bf5", "SCAN": "#4c8bf5", "CENTER": "#a970ff", "PLAN": "#a970ff", "GRASP": "#f5a623",
               "PLACE": "#f5a623", "WAIT": "#8a8f98", "PAUSED": "#e5484d", "COOLING": "#e5484d", "DONE": "#30a46c"}


# ---------------- 웹 보드 (메인 스레드가 쓰고, 웹 스레드는 복사본만 읽음) ----------------
class Board:
    def __init__(self, cfg):
        self.lock = threading.Lock()
        self.t0 = time.time()
        names = {int(c): v.get("name", f"cls{c}") for c, v in cfg["classes"].items()}
        self.d = {
            "state": "START", "detail": "", "since": time.time(), "paused": False,
            "classes": {c: {"name": names[c], "side": "left" if float(cfg["classes"][str(c)]["drop_xyz"][1]) > 0 else "right",
                            "sorted": 0, "attempts": 0, "fails": 0} for c in names},
            "attempts": 0, "success": 0, "consec_fail": 0, "skipped": [], "target": None, "plan": None, "center": None,
            "recent": collections.deque(maxlen=15), "events": collections.deque(maxlen=40), "temps": {},
            "cycle_s": collections.deque(maxlen=20), "demos": DB.counts(), "timing": {},
        }

    def set(self, **kw):
        with self.lock:
            if "state" in kw and kw["state"] != self.d["state"]:
                self.d["since"] = time.time()
            self.d.update(kw)

    def event(self, msg):
        print(msg)
        with self.lock:
            self.d["events"].appendleft(f"{time.strftime('%H:%M:%S')}  {msg}")

    def snapshot(self, arm, vision, monitor):
        with self.lock:
            d = {k: (list(v) if isinstance(v, collections.deque) else v) for k, v in self.d.items()}
        d["uptime"] = time.time() - self.t0
        d["in_state"] = time.time() - d["since"]
        d["joints"] = {A.SHORT[n]: round(v, 1) for n, v in (arm.last or {}).items()}
        d["seg_ms"] = round(vision.ms, 1) if vision is not None else None
        d["fps"] = round(monitor.fps, 1) if monitor is not None else None
        d["state_color"] = STATE_COLOR.get(d["state"].split()[0], "#8a8f98")
        d["classes"] = {str(k): v for k, v in d["classes"].items()}
        return d


# ---------------- 웹 서버 : MJPEG 영상 + /status (JSON) + /img (시도 사진) + / (대시보드) ----------------
class Dashboard:
    """auto.Streamer 와 같은 방식 (watching / publish / close) + 상태 JSON + 대시보드 페이지"""

    def __init__(self, port, board, channels=("color", "depth")):
        self.board, self.arm, self.vision, self.monitor = board, None, None, None
        self.frames = {c: (None, 0) for c in channels}
        self.clients = {c: 0 for c in channels}
        self.cond = threading.Condition()
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def send_body(self, body, ctype, code=200):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/":
                    return self.send_body(PAGE.encode(), "text/html; charset=utf-8")
                if path == "/status":
                    snap = dash.board.snapshot(dash.arm, dash.vision, dash.monitor)
                    return self.send_body(json.dumps(snap, ensure_ascii=False, default=float).encode(), "application/json")
                m = re.fullmatch(r"/img/(\d{4}_(?:plan|view)\.jpg)", path)
                if m:
                    f = SORT_DIR / "images" / m.group(1)
                    if f.exists():
                        return self.send_body(f.read_bytes(), "image/jpeg")
                    return self.send_error(404)
                ch = path.lstrip("/")
                if ch not in dash.frames:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with dash.cond:
                    dash.clients[ch] += 1
                seq = -1
                try:
                    while True:
                        with dash.cond:
                            dash.cond.wait_for(lambda: dash.frames[ch][1] != seq, timeout=2.0)
                            jpeg, seq = dash.frames[ch]
                        if jpeg is not None:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with dash.cond:
                        dash.clients[ch] -= 1

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def watching(self, channel=None):
        return self.clients.get(channel, 0) > 0 if channel else any(v > 0 for v in self.clients.values())

    def publish(self, channel, frame):
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, A.JPEG_QUALITY])
        if ok:
            with self.cond:
                self.frames[channel] = (jpg.tobytes(), self.frames[channel][1] + 1)
                self.cond.notify_all()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class SortMonitor(C.CenterMonitor):
    """center.py 화면 + 집기 계획 그림 (pick.py 와 같음)"""
    ov = None

    def draw_color(self, img, objects):
        img = super().draw_color(img, objects)
        return GC.draw_overlay(img, self.ov)


# ---------------- 스캔 : 초기 자세에서 집을 물체 고르기 ----------------
def in_zone(P_b, cfg, sc):
    if abs(P_b[1]) > sc["pick_area_y_max"]:
        return True
    return any(np.hypot(P_b[0] - c["drop_xyz"][0], P_b[1] - c["drop_xyz"][1]) <= sc["zone_radius_mm"]
               for c in cfg["classes"].values())


def scan(arm, vision, calib, cfg, sc, skipped):
    """초기 자세에서 집을 물체 → (가장 높은 물체 dict, 후보 수, 구역 안 수) / 없으면 (None, 0, n)"""
    M.wait_still(arm, **C.SETTLE)
    joints = M.read_avg(arm, n=3)
    seq = vision.latest()[3]
    best, n_cand, n_zone = None, 0, 0
    for _ in range(3):                                      # 3 프레임 중 물체가 가장 많이 보인 것
        _, _, objects, seq = vision.read(seq)
        cands, zone = [], 0
        for o in objects:
            if o["xyz"] is None or o["depth"] < C.HOME_MIN_DEPTH:
                continue
            Pb = calib.cam_to_base(o["xyz"], joints)
            if in_zone(Pb, cfg, sc):
                zone += 1
                continue
            if any(np.linalg.norm(Pb[:2] - np.array(s["xy"])) < 25.0 for s in skipped):
                continue
            cands.append((Pb, o))
        if len(cands) >= n_cand:
            n_cand, n_zone = len(cands), zone
            best = max(cands, key=lambda c: c[0][2]) if cands else None
    if best is None:
        return None, 0, n_zone
    Pb, o = best
    return {"P": Pb, "uv": o["center"], "cls": o["cls"], "conf": o["conf"]}, n_cand, n_zone


def home_fast(arm, home):
    """이미 위에 있을 때 (구역에 놓은 뒤 · 관찰 자세) : 한 번 더 올리지 않고 바로 초기 자세로 (조금 움직이는 관절도 빨리)"""
    A.go_home(arm, home, min_speed=A.FAST_MIN_SPEED, stall_ok=A.HOME_STALL_OK, timeout=4.0)


class Timer:
    """한 바퀴 단계별 걸린 시간 (초)"""
    def __init__(self):
        self.t0 = self.t = time.time()
        self.d = {}

    def mark(self, name):
        now = time.time()
        self.d[name] = round(self.d.get(name, 0.0) + now - self.t, 2)
        self.t = now

    def total(self):
        return round(time.time() - self.t0, 1)

    def text(self):
        return " | ".join(f"{k} {v:.1f}" for k, v in self.d.items()) + f" = {self.total():.1f}s"


def obj_key(P_b):
    return (int(round(P_b[0] / 20.0)), int(round(P_b[1] / 20.0)))


def cool_down(arm, calib, home, board, sc):
    temps = M.read_temps(arm)
    hot = max(temps.values()) if temps else 0
    board.set(temps=temps)
    if hot < sc["temp_park_c"]:
        return
    board.set(state="COOLING", detail=f"servo {hot}°C ≥ {sc['temp_park_c']:.0f}")
    board.event(f"🌡 서보 {hot}°C → 팔을 접고 {sc['temp_resume_c']:.0f}°C 까지 식힘")
    M.park(arm, calib.kin, home)
    while True:
        time.sleep(10.0)
        temps = M.read_temps(arm)
        board.set(temps=temps)
        if temps and max(temps.values()) < sc["temp_resume_c"]:
            break
    board.event("🌡 식음 → 다시 시작")
    arm.setup()
    arm.set_torque_limit(A.ARM_TORQUE)
    A.go_home(arm, home)


# ---------------- 분류 구역 확인 (놓지 않고 가서 멈춰 보기) ----------------
def test_zones(args):
    """python3 auto.py --test-zones : 초기 자세 → 왼쪽 구역 위 → (3초) → 초기 자세 → 오른쪽 구역 위 → (3초) → 초기 자세.  그리퍼는 그대로"""
    calib = G.Calibration.load()
    cfg = GC.load_config()
    arm = A.Arm()
    kin = calib.kin
    home = A.load_home(arm)
    moved = False
    try:
        arm.setup()
        moved = True
        arm.set_torque_limit(A.ARM_TORQUE)
        print("  3초 뒤 초기 자세로 … (팔 주변 비우기, 멈추려면 Ctrl+C)")
        time.sleep(3.0)
        A.go_home(arm, home)
        for c, v in sorted(cfg["classes"].items()):
            side = "왼쪽" if float(v["drop_xyz"][1]) > 0 else "오른쪽"
            j = None
            for pitch in (90.0, 80.0, 70.0, 60.0):
                j = kin.ik(np.asarray(v["drop_xyz"], float), pitch, arm.goal)
                if j is not None and G.in_limits(arm, j, G.MOVE_JOINTS):
                    break
                j = None
            if j is None:
                print(f"✖ cls{c} {v['name']} {side} {v['drop_xyz']} : 팔이 닿지 않음")
                continue
            print(f"➡ cls{c} {v['name']} → {side} {v['drop_xyz']} (기울기 {pitch:.0f}°) — 받침대·케이블과 부딪히지 않는지 보세요")
            if not M.safe_move(arm, kin, j, float(v["drop_xyz"][2]) - 15.0):
                print("   ✖ 안전한 경로를 못 찾음")
                continue
            M.wait_still(arm, **C.SETTLE)
            now = M.read_avg(arm, n=3)
            print(f"   도착 : 그리퍼 끝 {np.round(kin.tip(now), 0).tolist() if now else '?'} mm → 3초 뒤 초기 자세로")
            time.sleep(3.0)
            home_fast(arm, home)
        print("✅ 확인 끝 (좌표를 바꾸려면 pick_config.json 의 classes.drop_xyz)")
    except KeyboardInterrupt:
        print("\n⏹ 멈춤 (Ctrl+C)")
    finally:
        if moved and arm.goal is not None:
            arm.hold()
        arm.close()


# ---------------- 실행 ----------------
def run(args):
    calib = G.Calibration.load()
    if calib is None:
        raise SystemExit(f"보정 파일 {G.CALIB_FILE} 이 없음")
    cfg = GC.load_config()
    sc = dict(DEFAULT_SORT, **cfg.get("sort", {}))
    board = Board(cfg)
    camera = A.D405Thread()
    dash = Dashboard(A.PORT, board)
    arm = A.Arm()
    vision = A.Vision(camera, arm)
    monitor = SortMonitor(camera, dash, arm, vision)
    dash.arm, dash.vision, dash.monitor = arm, vision, monitor
    P.DATA_DIR = SORT_DIR                                   # 시도 기록은 sort_data/ 에 (pick.py 와 같은 형식)
    rec_args = type("Args", (), {"mode": "normal", "tag": "sort"})()
    kin = calib.kin
    home = A.load_home(arm)
    pitch_v, _ = C.vertical_pitch(calib, home)
    ref = C.view_ref(home, pitch_v)

    print(f"브라우저에서 http://<Orin IP>:{A.PORT} 로 모니터링 (Ctrl+C로 종료)")
    for c, v in cfg["classes"].items():
        side = "왼쪽" if float(v["drop_xyz"][1]) > 0 else "오른쪽"
        print(f"   cls{c} {v['name']} → 로봇 {side} {v['drop_xyz']} | 성공 시연 {DB.counts().get(int(c), 0)}개")
    if not DB.counts():
        print("⚠️ 시연이 하나도 없음 → 집을 수 없음. 먼저 python3 demo.py")

    skipped, fails_at, sorted_n = [], {}, 0
    moved = False
    try:
        arm.setup()
        moved = True
        arm.set_torque_limit(A.ARM_TORQUE)
        for s in range(int(A.START_DELAY), 0, -1):
            board.set(state="HOME", detail=f"start in {s}s")
            monitor.state = f"HOME in {s}s"
            print(f"  {s}초 뒤 초기 자세로 이동 … (팔 주변 비우기, 멈추려면 Ctrl+C)")
            time.sleep(1.0)
        if not A.go_home(arm, home):
            raise RuntimeError("초기 자세 도착 실패")
        board.event("▶ 자동 분류 시작")
        with M.Keys() as keys:
            while True:
                # ---------- 키 · 일시정지 · 온도 ----------
                k = keys.get()
                if k == "q":
                    break
                if k == "r":
                    skipped.clear()
                    board.set(skipped=[])
                    board.event("건너뛴 물체 목록 지움")
                if k == "p" or (board.d["consec_fail"] >= sc["pause_after_fails"] and not board.d["paused"]):
                    if k != "p":
                        board.event(f"⏸ 연속 {board.d['consec_fail']}번 실패 → 일시정지 (터미널 [p] 다시 / [q] 끝)")
                    board.set(state="PAUSED", paused=True, detail="[p] resume / [q] quit")
                    monitor.state = "PAUSED - [p] resume / [q] quit"
                    if keys.wait("pq", arm, monitor) == "q":
                        break
                    board.set(paused=False, consec_fail=0)
                    board.event("▶ 다시 시작")
                skipped[:] = [s for s in skipped if time.time() - s["t"] < sc["skip_seconds"]]
                board.set(skipped=[{"xy": [round(v) for v in s["xy"]], "why": s["why"]} for s in skipped],
                          demos=DB.counts())
                cool_down(arm, calib, home, board, sc)
                if args.max and sorted_n >= args.max:
                    board.set(state="DONE", detail=f"{sorted_n} sorted (--max)")
                    board.event(f"✅ {sorted_n}개 분류 → 끝 (--max)")
                    break

                # ---------- 1) 스캔 ----------
                board.set(state="SCAN", detail="", target=None, plan=None)
                monitor.state, monitor.ov = "SCAN", None
                cfg = GC.load_config()
                tm = Timer()
                tgt, n_cand, n_zone = scan(arm, vision, calib, cfg, sc, skipped)
                if tgt is None:
                    board.set(state="WAIT", detail=f"no object to sort (in zones {n_zone}, skipped {len(skipped)})")
                    monitor.state = "WAIT - all sorted"
                    time.sleep(sc["empty_wait"])
                    continue
                t_cycle = tm.t0
                tm.mark("scan")
                key = obj_key(tgt["P"])
                name = cfg["classes"].get(str(tgt["cls"]), {}).get("name", f"cls{tgt['cls']}")
                board.set(target={"cls": tgt["cls"], "name": name, "conf": round(tgt["conf"], 2),
                                  "P_home": [round(v, 1) for v in tgt["P"]], "candidates": n_cand})

                def skip(why):
                    skipped.append({"xy": tgt["P"][:2].tolist(), "t": time.time(), "why": why})
                    board.event(f"⏭ 건너뜀 cls{tgt['cls']} @ ({tgt['P'][0]:.0f}, {tgt['P'][1]:.0f}) : {why}")

                # ---------- 2) 정중앙 ----------
                board.set(state="CENTER")
                cres = C.center_on_target(arm, calib, vision, monitor, home, camera, pitch_v, args.dist, near=tgt["uv"], known=tgt)
                C.log_result(cres)
                if cres["steps"] and not cres["ok"]:
                    cres = C.recenter_here(arm, calib, vision, monitor, camera, home, pitch_v, cres)
                    C.log_result(cres)
                last = cres["steps"][-1] if cres["steps"] else None
                board.set(center={"ok": cres["ok"], "a_err": cres.get("a_err_mm"), "fixes": len(cres["steps"]) - 1 if last else None,
                                  "lateral": last["lateral_mm"] if last else None, "dist_err": last["dist_err_mm"] if last else None})
                tm.mark("center")
                if last is None or (not cres["ok"] and last["lateral_mm"] > sc["center_ok_mm"]):
                    skip(f"center: {cres['why']}")
                    home_fast(arm, home)
                    continue

                # ---------- 3) 계획 (연속 plan_stable 번) ----------
                board.set(state="PLAN")
                stable, p, t, t_end = 0, None, None, time.time() + sc["plan_timeout"]
                while time.time() < t_end and stable < sc["plan_stable"]:
                    t, p, ov, frame = P.plan_now(arm, vision, calib, camera, cfg, "normal", ref)
                    monitor.ov = ov
                    stable = stable + 1 if (p is not None and p["ok"]) else 0
                tm.mark("plan")
                if stable < sc["plan_stable"]:
                    why = p["why"] if p is not None else "object not measured"
                    skip(f"plan: {why}")
                    monitor.ov = None
                    home_fast(arm, home)                    # 관찰 자세 = 물체 150mm 위 → 바로 복귀
                    continue
                gp = p["params"]
                board.set(plan={"cls": t["cls"], "height": round(t["height"], 1), "stacked": t["stacked"], "tilt": round(t["tilt"], 1),
                                "short": round(t["short"], 1), "long": round(t["long"], 1), "pitch": p["pitch"], "phi": round(p["phi"]),
                                "roll": round(p["roll"]), "depth": round(-gp["below"], 1), "along": round(gp["along"], 1),
                                "side": p["side_name"], "open": round(gp["open"], 1), "db": gp["db"]})

                # ---------- 4) 집기 → 5) 놓기 ----------
                board.set(state="GRASP")
                monitor.state = "GRASPING"
                res = GC.execute(arm, calib, p, t)
                tm.mark("grasp")
                placed = None
                if res["success"]:
                    board.set(state="PLACE")
                    monitor.state = "PLACING"
                    _, c = GC.class_cfg(cfg, t["cls"])
                    placed = GC.place(arm, calib, c["drop_xyz"], gp["open"], min(t["top_z"] + 30.0, c["drop_xyz"][2] - 15.0))
                    tm.mark("place")
                else:
                    M.release_gripper(arm, gp["open"], wait=0.25)
                    M.raise_tip(arm, kin, 30.0)
                ok = bool(res["success"]) and placed == "zone"
                rec = P.attempt_record(rec_args, t, p, cres, res, placed, cfg)
                rec["timing"] = dict(tm.d)
                i = P.save_attempt(rec, frame, ov, t)
                monitor.ov = None

                # ---------- 6) 기록 · 보드 ----------
                with board.lock:
                    cl = board.d["classes"].setdefault(t["cls"], {"name": f"cls{t['cls']}", "side": "?", "sorted": 0, "attempts": 0, "fails": 0})
                    cl["attempts"] += 1
                    board.d["attempts"] += 1
                    if ok:
                        cl["sorted"] += 1
                        board.d["success"] += 1
                        board.d["consec_fail"] = 0
                    else:
                        cl["fails"] += 1
                        board.d["consec_fail"] += 1
                    board.d["cycle_s"].append(round(time.time() - t_cycle, 1))
                    board.d["timing"] = dict(tm.d)
                    board.d["recent"].appendleft({"id": i, "time": time.strftime("%H:%M:%S"), "cls": t["cls"], "ok": ok,
                                                  "result": res["result"] + ("" if placed in (None, "zone") else f"/{placed}"),
                                                  "depth": round(-gp["below"], 1), "along": round(gp["along"], 1),
                                                  "pitch": p["pitch"], "side": p["side_name"], "height": round(t["height"], 1),
                                                  "stacked": t["stacked"], "img": f"{i:04d}_plan.jpg"})
                if ok:
                    sorted_n += 1
                    fails_at.pop(key, None)
                    side = "왼쪽" if c["drop_xyz"][1] > 0 else "오른쪽"
                    board.event(f"✅ cls{t['cls']} {name} → {side} ({time.time() - t_cycle:.0f}s) | 기록 {i}")
                else:
                    fails_at[key] = fails_at.get(key, 0) + 1
                    board.event(f"✖ cls{t['cls']} {name} 실패 ({res['result']}{'' if placed in (None, 'zone') else ', 놓기 ' + str(placed)})"
                                f" {fails_at[key]}/{sc['max_attempts']} | 기록 {i}")
                    if fails_at[key] >= sc["max_attempts"]:
                        skip(f"{fails_at[key]} fails")
                        fails_at.pop(key, None)
                board.set(state="HOME", detail="")
                monitor.state = "HOME"
                if placed == "zone":
                    home_fast(arm, home)                    # 구역에서 이미 30mm 올렸음
                else:
                    M.go_home_safe(arm, kin, home)          # 물체 더미 근처 → 먼저 올리고
                tm.mark("home")
                print(f"   ⏱ {tm.text()}")
                board.set(timing=dict(tm.d))
    except KeyboardInterrupt:
        print("\n⏹ 멈춤 (Ctrl+C)")
    finally:
        d = board.d
        print(f"===== 분류 {d['success']} / 시도 {d['attempts']} | "
              + " | ".join(f"cls{c} {v['name']} {v['sorted']}" for c, v in d["classes"].items()) + f" | 기록 {SORT_DIR} =====")
        if moved and arm.goal is not None:
            arm.hold()
        monitor.stop()
        vision.stop()
        arm.close()
        camera.stop()
        dash.close()


# ---------------- 대시보드 페이지 (보기만 : 0.7초마다 /status) ----------------
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SO-101 Sorter</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#262a33;--text:#e6e8ec;--dim:#8a8f98;--ok:#30a46c;--bad:#e5484d;--warn:#f5a623;--left:#c8a165;--right:#2a9d6f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Noto Sans KR",sans-serif}
header{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:10px 16px;border-bottom:1px solid var(--line)}
h1{font-size:16px;margin:0 8px 0 0;font-weight:600}
.badge{padding:3px 10px;border-radius:999px;font-weight:600;font-size:13px;color:#fff}
.muted{color:var(--dim)}.grid{display:grid;gap:12px;padding:12px 16px;grid-template-columns:minmax(0,2fr) minmax(0,1fr)}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}
.card h2{font-size:13px;margin:0 0 8px;color:var(--dim);font-weight:600;letter-spacing:.02em}
img.live{width:100%;display:block;border-radius:6px;background:#000}
.bins{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.bin{border-radius:8px;padding:10px;border:1px solid var(--line)}.bin .n{font-size:34px;font-weight:700;line-height:1}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 12px}.kv div:nth-child(odd){color:var(--dim)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.stat .v{font-size:20px;font-weight:700}.stat .k{color:var(--dim);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--dim);font-weight:500}td img{height:40px;border-radius:4px;display:block}
.ok{color:var(--ok)}.bad{color:var(--bad)}.events{max-height:220px;overflow:auto;font:12px/1.5 ui-monospace,Menlo,monospace;color:#c9ccd2}
.wide{grid-column:1/-1}.scroll{overflow-x:auto}.temp-hot{color:var(--bad);font-weight:600}.temp-warm{color:var(--warn)}
</style></head><body>
<header><h1>SO-101 Sorter · D405</h1><span id="state" class="badge">-</span><span id="detail" class="muted"></span>
<span class="muted" style="margin-left:auto" id="meta"></span></header>
<div class="grid">
 <div class="card"><h2>LIVE — 노랑 = 고정 손가락, 하늘 = 움직이는 손가락, 노란 X = 광축</h2><img class="live" src="/color" alt="color stream"></div>
 <div style="display:grid;gap:12px;align-content:start">
  <div class="card"><h2>분류 결과</h2><div class="bins" id="bins"></div></div>
  <div class="card"><h2>성능</h2><div class="stats" id="stats"></div></div>
  <div class="card"><h2>지금 물체 · 계획</h2><div class="kv" id="target"></div></div>
 </div>
 <div class="card"><h2>DEPTH</h2><img class="live" src="/depth" alt="depth stream"></div>
 <div class="card"><h2>팔</h2><div class="kv" id="arm"></div></div>
 <div class="card wide scroll"><h2>최근 시도</h2><table><thead><tr><th>시각</th><th>#</th><th>클래스</th><th>결과</th><th>높이</th><th>깊이</th>
  <th>고정 손가락</th><th>기울기</th><th>손가락 쪽</th><th>계획 사진</th></tr></thead><tbody id="recent"></tbody></table></div>
 <div class="card wide"><h2>이벤트</h2><div class="events" id="events"></div></div>
</div>
<script>
const $=id=>document.getElementById(id), esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt=s=>{s=Math.floor(s);return (s>=3600?Math.floor(s/3600)+"h ":"")+Math.floor(s%3600/60)+"m "+(s%60)+"s"};
const kv=o=>Object.entries(o).map(([k,v])=>`<div>${esc(k)}</div><div>${v}</div>`).join("");
async function tick(){
 try{
  const d=await (await fetch("/status",{cache:"no-store"})).json();
  const st=$("state");st.textContent=d.state;st.style.background=d.state_color;
  $("detail").textContent=d.detail||"";
  $("meta").textContent=`가동 ${fmt(d.uptime)} · 이 상태 ${fmt(d.in_state)} · seg ${d.seg_ms??"-"}ms · ${d.fps??"-"} fps`;
  $("bins").innerHTML=Object.entries(d.classes).map(([c,v])=>`<div class="bin" style="border-color:var(--${v.side==="left"?"left":"right"})">
   <div class="muted">${v.side==="left"?"← 왼쪽":"오른쪽 →"} · cls${c} ${esc(v.name)}</div><div class="n">${v.sorted}</div>
   <div class="muted">시도 ${v.attempts} · 실패 ${v.fails}</div></div>`).join("");
  const rate=d.attempts?Math.round(100*d.success/d.attempts)+"%":"-";
  const cyc=d.cycle_s.length?(d.cycle_s.reduce((a,b)=>a+b,0)/d.cycle_s.length).toFixed(0)+"s":"-";
  $("stats").innerHTML=[["성공률",rate],["시도",d.attempts],["연속 실패",d.consec_fail],["물체당",cyc]]
   .map(([k,v])=>`<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("")
   +`<div class="muted" style="grid-column:1/-1;font-size:12px">마지막 한 바퀴 : ${Object.entries(d.timing||{}).map(([k,v])=>`${esc(k)} ${v}s`).join(" · ")||"-"}</div>`;
  const t=d.target,p=d.plan,c=d.center,o={};
  if(t){o["목표"]=`cls${t.cls} ${esc(t.name)} (${t.conf})`;o["초기 자세 위치"]=t.P_home.join(", ")+" mm";o["후보"]=t.candidates}
  if(c){o["정중앙"]=`${c.ok?'<span class="ok">OK</span>':'<span class="bad">미달</span>'} 옆 ${c.lateral??"-"}mm · 거리 ${c.dist_err??"-"}mm · 고치기 ${c.fixes??"-"} · A ${c.a_err??"-"}mm`}
  if(p){o["물체"]=`높이 ${p.height}mm · ${p.short}×${p.long}mm · 기울기 ${p.tilt}°${p.stacked?" · 쌓임":""}`;
   o["집기"]=`깊이 ${p.depth}mm · 고정 손가락 +${p.along}mm · 벌림 ${p.open}°`;o["자세"]=`pitch ${p.pitch}° · roll ${p.roll}° · ${p.side}`;
   o["시연"]=`${p.db.n}개 (${p.db.level}, w ${p.db.wsum}) · 가까운 시연 ${p.db.nearest.join(", ")}`}
  o["시연 수"]=Object.entries(d.demos).map(([k,v])=>`cls${k} ${v}`).join(" · ")||"없음";
  o["건너뛴 물체"]=d.skipped.length?d.skipped.map(s=>`(${s.xy.join(",")}) ${esc(s.why)}`).join("<br>"):"없음";
  $("target").innerHTML=kv(o);
  const temps=Object.entries(d.temps).map(([k,v])=>`<span class="${v>=55?"temp-hot":v>=45?"temp-warm":""}">${esc(k.split("_").pop())} ${v}°C</span>`).join(" · ");
  $("arm").innerHTML=kv({"관절":Object.entries(d.joints).map(([k,v])=>`${k} ${v}`).join(" · ")||"-","온도":temps||"-","일시정지":d.paused?'<span class="bad">예</span>':"아니요"});
  $("recent").innerHTML=d.recent.map(r=>`<tr><td>${r.time}</td><td>${r.id}</td><td>cls${r.cls}</td>
   <td class="${r.ok?"ok":"bad"}">${r.ok?"✓":"✗"} ${esc(r.result)}</td><td>${r.height}${r.stacked?" (쌓임)":""}</td><td>${r.depth}</td><td>+${r.along}</td>
   <td>${r.pitch}°</td><td>${esc(r.side)}</td><td><a href="/img/${r.img}" target="_blank"><img src="/img/${r.img}" alt="plan ${r.id}"></a></td></tr>`).join("");
  $("events").innerHTML=d.events.map(esc).join("<br>");
 }catch(e){$("detail").textContent="연결 끊김 — 다시 연결 중…"}
}
setInterval(tick,700);tick();
</script></body></html>"""
