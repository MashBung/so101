# =====================================================================
# so101_last/auto.py : 초기 자세 + instance segmentation + 웹 모니터링
#   - 팔 설정값 : 이전 auto.py (so101_depth/common.py, so101_conformer/auto.py) 와 같음
#   - 보정 파일 : calibration/ 폴더 (my_follower.json, home_pose.json, cam_pitch.json)
#   - 검출     : instance_segmentation_orin 의 TensorRT 엔진 + 추론 코드를 그대로 불러 씀
#                물체마다 마스크 안쪽 깊이 → 카메라에서 수직으로 아래까지 거리 → 가장 가까운 것 = 맨 위 물체
#   - 웹 화면  : http://<Orin IP>:8000  → color (마스크·박스) + depth 영상, 상태·관절 각도 표시 (보기만)
#
#   실행 (Orin Nano) : cd ~/so101_last && python3 auto.py          → 자동 분류 (sorter.py : cls0 → 로봇 왼쪽, cls1 → 오른쪽) + 모니터링 웹
#                      cd ~/so101_last && python3 auto.py --max 10 → 10개 분류하면 멈춤
#                      cd ~/so101_last && python3 auto.py --test-zones → 분류 구역 (받침대 양옆) 위로 가서 멈춰 보기 (놓지 않음)
#                      cd ~/so101_last && python3 auto.py --home   → 예전 동작 : 초기 자세로 이동 후 대기
#                      cd ~/so101_last && python3 auto.py --view   → 팔에 아무 명령도 안 보냄 (읽기 + 화면만)
#                      --no-seg 를 붙이면 검출 없이 카메라 영상만
#   멈춤 : Ctrl+C (토크는 켜진 채로 그 자리에 멈춤)
#   ⚠️ 서보 통신은 메인 스레드에서만 함 (다른 스레드가 같이 읽으면 목표 위치가 조용히 무시됨)
# =====================================================================
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import scservo_sdk as scs

# ---------------- 설정 ----------------
ROOT = Path(__file__).resolve().parent                # so101_last (어디서 실행해도 경로가 맞게)
CALIB_DIR = ROOT / "calibration"
CALIB = CALIB_DIR / "my_follower.json"                # 관절 id·영점·범위 (LeRobot 보정 파일 복사본)
HOME_FILE = CALIB_DIR / "home_pose.json"              # 초기 자세 (서보 원시값)
CAM_FILE = CALIB_DIR / "cam_pitch.json"               # D405 기울기 (measure_cam_pitch.py 로 잰 값)

WIDTH, HEIGHT, FPS = 848, 480, 30   # D405 color + depth (depth는 color 좌표에 정렬)
PORT = 8000                      # 웹 화면
JPEG_QUALITY = 75
MAX_VALID_MM = 600.0             # 이보다 먼 depth 값은 노이즈로 보고 버림 (depth 화면 색 범위)

# ----- instance segmentation (이전 auto.py 와 같은 값) -----
SEG_DIR = ROOT / "instance_segmentation_orin"          # 추론 코드 (tensorrt_infer.py, onnx_infer.py) + 엔진이 있는 폴더 (CNN 백본, D405 데이터 2클래스)
ENGINE_PATH = SEG_DIR / "onnx/instance_segmentation_fp16.engine"
NUM_CLASSES = 2
CONF_THRES = 0.85                 # 이 신뢰도보다 낮은 검출은 버림
MIN_DEPTH_PX = 30                # 마스크 안에 유효한 depth 픽셀이 이보다 적으면 깊이를 모름
ERODE_PX = 5                     # 마스크 가장자리 이만큼(px) 깎고 깊이를 잼 (가장자리엔 뒤 배경 깊이가 섞임)
PRINT_MIN_SEC = 1.0              # 검출 결과가 바뀌면 터미널에 출력 (최소 간격, 초)

SERIAL_PORT = "/dev/ttyACM0"     # 팔이 연결된 포트
BAUD = 1_000_000                 # 통신 속도

# 서보 메모리 주소 (어느 칸에 쓰고 읽을지)
ADDR_TORQUE_ENABLE = 40          # 토크 켜기/끄기
ADDR_ACCELERATION = 41           # 가속도
ADDR_GOAL_POSITION = 42          # 목표 위치
ADDR_GOAL_VELOCITY = 46          # 이동 속도
ADDR_TORQUE_LIMIT = 48           # 토크 제한
ADDR_PRESENT_POSITION = 56       # 지금 위치

RESOLUTION = 4096                # 한 바퀴 = 4096 step
ZERO_RAW = 2047                  # 이 값이 0°
SPEED = 2250                     # 평소 속도 (약 198°/s) — write_smooth() 에 숫자를 안 넣으면 이 값
ACCEL = 80                       # 가속도
TORQUE_LIMIT = 600               # 처음 켤 때 토크 제한
ARM_TORQUE = 1000                # 켠 뒤 평소 토크 제한 (최대)
ALIGN_TORQUE = 600               # 물체 가까이에서 조종할 때 토크 제한 (닿아도 세게 누르지 않게, 이전 auto.py 와 같은 값)
MARGIN = 10                      # 관절 범위 끝에서 남길 여유 (step)
MIN_SPEED = 70                   # 가장 느린 속도 (0은 최고속이라 금지)
ARRIVE_TOL = 4.5                 # 도착으로 볼 오차 (°)
START_DELAY = 3.0                # 움직이기 전 대기 (초)
HOME_SPEED = 2250                # 초기 자세로 돌아갈 때 속도 (약 198°/s)
HOME_STALL_OK = 20.0             # 복귀 중 이 각도(°) 안에서 멈추면 도착으로 봄
FAST_MIN_SPEED = 600             # 길이 중요하지 않은 동작에서 관절 최저 속도 (약 53°/s)
IDLE_READ_SEC = 0.1              # 대기 중 관절을 읽는 간격 (웹 화면 표시용)

CAM_PITCH_OFFSET = 0.0           # 카메라 광축이 그리퍼 방향보다 더 아래를 보면 + (°). 모르면 0 — 목표(goal) 관절 기준 (이전 auto.py 와 같음)
CAM_PITCH_OFFSET_READ = 0.0      # 같은 값을 '읽은' 관절 기준으로 (팔이 처져서 읽은 값 ≠ 목표) — 웹 화면 표시용
if CAM_FILE.exists():
    _cam = json.loads(CAM_FILE.read_text())
    CAM_PITCH_OFFSET = float(_cam["cam_pitch_offset"])
    CAM_PITCH_OFFSET_READ = float(_cam["cam_pitch"]) - float(_cam.get("grip_pitch_read", _cam["grip_pitch_goal"]))

# 팔을 옆에서 본 링크 길이 (앞 x, 위 z) mm, 0° 자세 기준 (이전 auto.py 와 같음)
UPPER = np.array([28.0, 112.6])      # shoulder_lift 축 → elbow 축
LOWER = np.array([134.9, 5.2])       # elbow 축 → wrist_flex 축
SHOULDER_Z = 116.6                   # 책상에서 shoulder_lift 축 높이
GRIPPER = np.array([159.2, -7.9])    # wrist_flex 축 → 그리퍼 끝

SHORT = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow",
         "wrist_flex": "flex", "wrist_roll": "roll", "gripper": "grip"}


def raw_to_deg(raw):             # 서보 값 → 각도
    return (raw - ZERO_RAW) * 360 / RESOLUTION


def deg_to_raw(deg):             # 각도 → 서보 값
    return round(deg * RESOLUTION / 360 + ZERO_RAW)


# ---------------- 팔을 옆에서 본 계산 (앞 r, 위 z) ----------------
def _rot(q, v):                  # 벡터 v 를 q 라디안 회전 (+ 각도면 앞으로 숙임)
    c, s = np.cos(q), np.sin(q)
    return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c])


def wrist_pos(lift_deg, elbow_deg):
    """shoulder_lift 축에서 본 wrist_flex 축 위치 (앞 r, 위 z) mm"""
    q1, q2 = np.radians(lift_deg), np.radians(elbow_deg)
    return _rot(q1, UPPER) + _rot(q1 + q2, LOWER)


def tip_z(lift_deg, elbow_deg, pitch_deg):
    """책상에서 그리퍼 끝 높이 (mm)"""
    return SHOULDER_Z + wrist_pos(lift_deg, elbow_deg)[1] + _rot(np.radians(pitch_deg), GRIPPER)[1]


def pitch_of(j):
    """그리퍼 기울기 = lift + elbow + wrist (°)"""
    return j["shoulder_lift"] + j["elbow_flex"] + j["wrist_flex"]


# ---------------- 1) D405 카메라 스레드 ----------------
class D405Thread:
    """D405 color + (color에 정렬된) depth를 다른 스레드에서 계속 읽고, 가장 최근 한 쌍만 들고 있음"""

    def __init__(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
        config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
        profile = self.pipeline.start(config)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()   # 값 × scale = m
        self.align = rs.align(rs.stream.color)   # depth를 color 좌표에 맞춤
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.fx, self.fy, self.ppx, self.ppy = intr.fx, intr.fy, intr.ppx, intr.ppy   # px ↔ mm (depth는 color 에 정렬됨)

        self.color = self.depth_mm = None
        self.seq = 0             # 새 프레임마다 +1
        self.running = True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                frames = self.align.process(self.pipeline.wait_for_frames(timeout_ms=2000))
            except RuntimeError:
                continue
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if not c or not d:
                continue
            color = np.asanyarray(c.get_data()).copy()                                   # (H,W,3) BGR
            depth_mm = np.asanyarray(d.get_data()).astype(np.float32) * (self.depth_scale * 1000)   # (H,W) mm, 0 = 측정 실패
            with self.cond:
                self.color, self.depth_mm = color, depth_mm
                self.seq += 1
                self.cond.notify_all()

    def read(self, last_seq):
        """last_seq 다음 프레임이 올 때까지 기다림 → (color, depth_mm, 프레임 번호)
        여러 스레드가 같이 불러도 됨 (각자 자기 last_seq 를 들고 있음). 받은 배열은 고치지 말고 copy 해서 쓸 것"""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout=2.0)
            return self.color, self.depth_mm, self.seq

    def stop(self):
        self.running = False
        self.thread.join(timeout=2.0)
        self.pipeline.stop()


# ---------------- 2) 웹 화면 (MJPEG, 보기만) ----------------
class Streamer:
    """채널마다 최신 JPEG 하나씩 들고 있다가 /<채널> 로 MJPEG 전송.  보는 사람이 없으면 인코딩도 안 함"""
    CAPTIONS = {
        "color": "color (초록 = 맨 위 물체, 주황 = 나머지, 숫자 = 카메라에서 수직 아래 거리 mm)",
        "depth": f"depth (0 ~ {int(MAX_VALID_MM)} mm, 검정 = 측정 실패)",
        "height": "height map (로봇 좌표, 위 = 로봇 앞, 0~100mm 색, 회색 = 안 보이는 곳) | 오른쪽 = top 물체 crop 128mm",
    }

    def page(self):
        cells = "".join(f"<div class='cell'><div>{self.CAPTIONS.get(c, c)}</div><img src='/{c}'></div>" for c in self.frames)
        return ("<!doctype html><html><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'><title>SO-101 capstone</title>"
                "<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif}"
                "h1{font-size:16px;margin:8px 12px}.row{display:flex;flex-wrap:wrap;gap:8px;padding:0 8px 8px}"
                ".cell{flex:1 1 420px;min-width:0}.cell div{font-size:13px;margin:2px 4px}img{width:100%;display:block}</style>"
                f"</head><body><h1>SO-101 capstone · D405</h1><div class='row'>{cells}</div></body></html>")

    def __init__(self, port, channels=("color", "depth")):
        self.frames = {c: (None, 0) for c in channels}    # 채널 → (jpeg, seq)
        self.clients = {c: 0 for c in channels}             # 채널마다 지금 보고 있는 연결 수
        self.cond = threading.Condition()
        streamer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    body = streamer.page().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                ch = self.path.lstrip("/")
                if ch not in streamer.frames:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with streamer.cond:
                    streamer.clients[ch] += 1
                seq = -1
                try:
                    while True:
                        with streamer.cond:
                            streamer.cond.wait_for(lambda: streamer.frames[ch][1] != seq, timeout=2.0)
                            jpeg, seq = streamer.frames[ch]
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with streamer.cond:
                        streamer.clients[ch] -= 1

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def watching(self, channel=None):
        return self.clients.get(channel, 0) > 0 if channel else any(v > 0 for v in self.clients.values())

    def publish(self, channel, frame):
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with self.cond:
                self.frames[channel] = (jpg.tobytes(), self.frames[channel][1] + 1)
                self.cond.notify_all()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


# ---------------- 3) 비전 스레드 : instance segmentation + 깊이 ----------------
class Vision:
    """새 카메라 프레임마다 instance segmentation → 물체마다 깊이·3D 위치 → 가장 최근 결과만 들고 있음
    objects 는 맨 위 (카메라에서 중력 방향으로 가장 가까운) 물체부터. 맨 위 물체는 top=True
    ⚠️ 서보는 읽지 않음 — 카메라 기울기는 메인 스레드가 넣어 둔 arm.last 로 계산"""

    def __init__(self, camera, arm=None):
        if str(SEG_DIR) not in sys.path:
            sys.path.append(str(SEG_DIR))                   # instance_segmentation_conformer 의 추론 코드를 그대로 씀
        import pycuda.autoinit                              # CUDA 컨텍스트 (메인 스레드에서 만듦)
        from tensorrt_infer import TRTSegmenter             # TensorRT 엔진 실행
        from onnx_infer import postprocess                  # NMS + 마스크 조립 (numpy)
        self.ctx = pycuda.autoinit.context
        self.segmenter = TRTSegmenter(str(ENGINE_PATH))
        self.postprocess = postprocess
        self.kernel = np.ones((ERODE_PX * 2 + 1, ERODE_PX * 2 + 1), np.uint8)
        self.camera, self.arm = camera, arm
        self.color = self.depth_mm = None
        self.objects, self.seq, self.ms, self.error = [], 0, 0.0, None
        self.running = True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def cam_pitch(self):
        """카메라 광축이 수평에서 아래로 기운 각도 (°). 관절 값을 아직 모르면 90 (바로 아래)"""
        j = self.arm.last if self.arm is not None else None
        return pitch_of(j) + CAM_PITCH_OFFSET_READ if j else 90.0

    def _loop(self):
        self.ctx.push()                                     # 메인 스레드에서 만든 CUDA 컨텍스트를 이 스레드에서도 씀
        try:
            seq = 0
            while self.running:
                color, depth_mm, seq = self.camera.read(seq)
                if color is None:
                    continue
                t0 = time.time()
                objects = self.analyze(color, depth_mm)
                with self.cond:
                    self.color, self.depth_mm, self.objects = color, depth_mm, objects
                    self.ms = (time.time() - t0) * 1000
                    self.seq += 1
                    self.cond.notify_all()
        except Exception as e:                              # 스레드 안 에러는 조용히 사라지므로 터미널·화면에 남김
            self.error = repr(e)
            print(f"⚠️ 비전 스레드 멈춤 : {self.error}")
            with self.cond:
                self.cond.notify_all()
        finally:
            self.ctx.pop()

    def analyze(self, color, depth_mm):
        """프레임 1장 → 물체 목록 (맨 위부터)
        물체 = {cls, conf, box (x1,y1,x2,y2 px), mask, center (무게중심 px), depth (mm),
                xyz (카메라 좌표 mm : 오른쪽 X, 아래 Y, 앞 Z), down (카메라에서 수직 아래 거리 mm), top}"""
        h, w = color.shape[:2]
        output, proto = self.segmenter(color)
        boxes, conf, cls, masks = self.postprocess(output, proto, h, w, nc=NUM_CLASSES, conf_thres=CONF_THRES, iou_thres=0.7)
        t = np.radians(self.cam_pitch())
        cos_t, sin_t = np.cos(t), np.sin(t)
        cam = self.camera
        objects = []
        for i in range(len(boxes)):
            m = masks[i]
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            u, v = float(xs.mean()), float(ys.mean())       # 마스크 무게중심 (박스 중심보다 물체 모양에 맞음)
            inner = cv2.erode(m.astype(np.uint8), self.kernel).astype(bool)   # 가장자리를 깎은 안쪽
            d = depth_mm[inner if inner.sum() >= MIN_DEPTH_PX else m]
            d = d[(d > 0) & (d < MAX_VALID_MM)]             # 0 = 측정 실패, 너무 먼 값 = 노이즈
            o = {"cls": int(cls[i]), "conf": float(conf[i]), "box": boxes[i], "mask": m,
                 "center": (u, v), "depth": None, "xyz": None, "down": None, "top": False}
            if len(d) >= MIN_DEPTH_PX:
                Z = float(np.median(d))                     # 카메라 광축 방향 거리 (mm)
                X, Y = (u - cam.ppx) / cam.fx * Z, (v - cam.ppy) / cam.fy * Z
                o.update(depth=Z, xyz=np.array([X, Y, Z]),
                         down=Y * cos_t + Z * sin_t)       # 중력 방향으로 카메라보다 얼마나 아래 → 작을수록 위
            objects.append(o)
        objects.sort(key=lambda o: (o["down"] is None, o["down"] or 0.0))   # 맨 위부터 (깊이 모르는 건 맨 뒤)
        if objects and objects[0]["down"] is not None:
            objects[0]["top"] = True
        return objects

    def latest(self):
        with self.cond:
            return self.color, self.depth_mm, self.objects, self.seq

    def read(self, last_seq):
        """last_seq 다음 결과가 올 때까지 기다림 → (color, depth_mm, objects, 결과 번호). 받은 배열은 고치지 말 것"""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running or self.error, timeout=2.0)
            return self.color, self.depth_mm, self.objects, self.seq

    def stop(self):
        self.running = False
        self.thread.join(timeout=3.0)
        if not self.thread.is_alive():
            del self.segmenter                              # CUDA 컨텍스트가 닫히기 전에 TensorRT 엔진 정리


def describe(objects):
    """터미널 출력용 한 줄"""
    if not objects:
        return "물체 없음"
    parts = []
    for o in objects:
        d = "?" if o["down"] is None else f"{o['down']:.0f}mm"
        parts.append(f"{'★맨위 ' if o['top'] else ''}cls{o['cls']}({o['conf']:.2f}, 아래 {d})")
    return f"{len(objects)}개 : " + " | ".join(parts)


# ---------------- 4) 모니터 스레드 : 영상 + 검출 결과 + 상태 글자 → 웹 ----------------
TOP_COLOR = (0, 255, 0)          # 맨 위 물체 (BGR 초록)
OBJ_COLOR = (0, 165, 255)        # 나머지 물체 (BGR 주황)


def put_text(img, text, org, scale, color, th=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3)   # 검은 테두리 (밝은 배경에서도 보이게)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th)


class Monitor:
    """영상에 검출 결과·상태·관절 각도를 그려서 웹으로 보냄 (검출을 돌린 바로 그 프레임에 그림)
    ⚠️ 서보는 절대 직접 읽지 않음 — 메인 스레드가 arm.last 에 넣어 둔 값만 씀"""

    def __init__(self, camera, streamer, arm=None, vision=None):
        self.camera, self.streamer, self.arm, self.vision = camera, streamer, arm, vision
        self.state = "START"                                # 메인 스레드가 바꿈 (화면 맨 위 글자)
        self.heightview = None                              # heightmap.HeightView (보정이 있을 때 main 에서 넣음)
        self.running = True
        self.fps, self._t, self._n = 0.0, time.time(), 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        seq, vseq = 0, 0
        while self.running:
            if self.vision is not None and self.vision.error is None:
                color, depth_mm, objects, vseq = self.vision.read(vseq)
            else:                                           # 검출 없음 (또는 비전 스레드가 멈춤) → 카메라 영상만
                color, depth_mm, seq = self.camera.read(seq)
                objects = []
            if color is None:
                continue
            self._n += 1
            if time.time() - self._t >= 1.0:
                self.fps, self._t, self._n = self._n / (time.time() - self._t), time.time(), 0
            if not self.streamer.watching():                # 보는 사람이 없으면 그리기·인코딩 생략
                continue
            if self.streamer.watching("color"):
                self.streamer.publish("color", self.draw_color(color.copy(), objects))   # copy : 원본 프레임에 그림이 남지 않게
            if self.streamer.watching("depth"):
                self.streamer.publish("depth", self.draw_depth(depth_mm, objects))
            if self.heightview is not None and self.streamer.watching("height"):
                try:
                    self.streamer.publish("height", self.heightview.render(depth_mm, objects, self.arm.last if self.arm else None))
                except Exception as e:                      # 높이 지도 에러로 화면 전체가 멈추지 않게
                    print(f"⚠️ height map : {e!r}")

    def draw_color(self, img, objects):
        h, w = img.shape[:2]
        for o in objects[::-1]:                             # 맨 위 물체를 마지막에 그림 (겹치면 위에 보이게)
            col = TOP_COLOR if o["top"] else OBJ_COLOR
            m = o["mask"]
            img[m] = (img[m] * 0.55 + np.array(col) * 0.45).astype(np.uint8)
            x1, y1, x2, y2 = o["box"].astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.circle(img, (int(o["center"][0]), int(o["center"][1])), 4, col, -1)
            dtxt = "?" if o["down"] is None else f"{o['down']:.0f}mm"
            put_text(img, f"{'TOP ' if o['top'] else ''}cls{o['cls']} {o['conf']:.2f} {dtxt}",
                     (x1, max(y1 - 6, 14)), 0.5, col)
        cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)   # 화면 중심
        lines = [(self.state, 0.7, (0, 255, 255), 2)]
        j = self.arm.last if self.arm is not None else None
        if j:
            lines.append((" ".join(f"{SHORT[n]} {j[n]:+.1f}" for n in SHORT if n in j), 0.5, (255, 255, 255), 1))
            p = pitch_of(j)
            lines.append((f"tip {tip_z(j['shoulder_lift'], j['elbow_flex'], p):.0f}mm | grip pitch {p:.1f} | "
                          f"cam pitch {p + CAM_PITCH_OFFSET_READ:.1f} deg", 0.5, (255, 255, 255), 1))
        else:
            lines.append(("joints ?", 0.5, (255, 255, 255), 1))
        if self.vision is None:
            lines.append((f"{self.fps:.0f} fps (no seg)", 0.5, (200, 200, 200), 1))
        elif self.vision.error:
            lines.append((f"VISION ERROR {self.vision.error[:60]}", 0.5, (0, 0, 255), 1))
        else:
            lines.append((f"objects {len(objects)} | seg {self.vision.ms:.0f}ms | {self.fps:.0f} fps", 0.5, (200, 200, 200), 1))
        y = 26
        for text, scale, col, th in lines:
            put_text(img, text, (10, y), scale, col, th)
            y += 26 if scale > 0.6 else 22
        return img

    def draw_depth(self, depth_mm, objects):
        valid = (depth_mm > 0) & (depth_mm < MAX_VALID_MM)
        g = np.clip(depth_mm / MAX_VALID_MM * 255, 0, 255).astype(np.uint8)
        img = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
        img[~valid] = 0                                     # 측정 실패 / 너무 먼 곳 = 검정
        h, w = depth_mm.shape
        for o in objects:                                   # 마스크 윤곽 → depth 와 마스크가 맞는지 확인용
            col = TOP_COLOR if o["top"] else (255, 255, 255)
            cnts, _ = cv2.findContours(o["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, col, 2)
            if o["down"] is not None:
                x1, y1 = o["box"][:2].astype(int)
                put_text(img, f"{o['down']:.0f}mm", (x1, max(y1 - 6, 14)), 0.5, col)
        patch = depth_mm[h // 2 - 4:h // 2 + 5, w // 2 - 4:w // 2 + 5]
        patch = patch[(patch > 0) & (patch < MAX_VALID_MM)]
        txt = f"center {np.median(patch):.0f}mm" if len(patch) else "center ?"
        cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
        put_text(img, txt, (10, 26), 0.7, (255, 255, 255), 2)
        return img

    def stop(self):
        self.running = False
        self.thread.join(timeout=3.0)


# ---------------- 5) 팔 (이전 auto.py 와 같음) ----------------
class Arm:
    def __init__(self):
        self.calib = json.loads(CALIB.read_text())          # 보정 파일 읽기
        self.names = list(self.calib)                       # 관절 이름 6개
        self.port = scs.PortHandler(SERIAL_PORT)            # 포트 준비
        if not self.port.openPort() or not self.port.setBaudRate(BAUD):   # 포트 열기 + 속도 맞추기
            raise RuntimeError(f"포트 열기 실패: {SERIAL_PORT}")
        self.packet = scs.PacketHandler(0)                  # 통신 규칙 (STS 서보 = 0)
        self.reader = scs.GroupSyncRead(self.port, self.packet, ADDR_PRESENT_POSITION, 2)   # 6개 위치 한 번에 읽기
        self.writer = scs.GroupSyncWrite(self.port, self.packet, ADDR_GOAL_POSITION, 2)     # 6개 목표 한 번에 쓰기
        self.writer_vel = scs.GroupSyncWrite(self.port, self.packet, ADDR_GOAL_VELOCITY, 2) # 6개 속도 한 번에 쓰기
        for n in self.names:
            self.reader.addParam(self.calib[n]["id"])       # 읽을 서보 id 등록
        self.goal = None                                    # 목표 자세 (관절 이름 → 각도)
        self.last = None                                    # 마지막으로 읽은 관절 각도 (웹 화면이 씀)

    def read_deg(self):
        if self.reader.txRxPacket() != scs.COMM_SUCCESS or any(
                len(self.reader.data_dict[self.calib[n]["id"]]) < 2 for n in self.names):
            return None                                     # 읽기 실패, 덜 왔으면 None
        now = {n: raw_to_deg(self.reader.getData(self.calib[n]["id"], ADDR_PRESENT_POSITION, 2))
               for n in self.names}                         # 관절 이름 → 지금 각도
        self.last = now
        return now

    def limits(self, name):
        c = self.calib[name]
        return raw_to_deg(c["range_min"] + MARGIN), raw_to_deg(c["range_max"] - MARGIN)   # (최소, 최대) 각도

    def clamped(self, name):
        lo, hi = self.limits(name)
        return max(lo, min(hi, self.goal[name]))            # 목표를 범위 안으로 자른 값

    def write(self):
        self.writer.clearParam()                            # 지난번에 담은 것 비우기
        for n in self.names:
            raw = deg_to_raw(self.clamped(n))               # 범위 안으로 자르고 서보 값으로
            self.writer.addParam(self.calib[n]["id"], [raw & 0xFF, (raw >> 8) & 0xFF])   # 아래 8비트, 위 8비트
        self.writer.txPacket()                              # 6개 한 번에 전송

    def write_smooth(self, speed=SPEED, min_speed=MIN_SPEED):
        """가장 멀리 가는 관절은 speed, 나머지는 거리 비율만큼 느리게 → 같이 도착
        min_speed 를 올리면 조금 움직이는 관절이 그만큼 빨리 먼저 도착함 (같이 도착은 깨짐)"""
        now = self.read_deg()
        if now is None:
            return self.write()                             # 못 읽으면 속도 조절 없이 그냥 보냄
        dist = {n: abs(self.clamped(n) - now[n]) for n in self.names}   # 관절마다 갈 거리
        longest = max(dist.values())                        # 가장 먼 거리
        self.writer_vel.clearParam()
        want = {}
        for n in self.names:
            v = speed if longest < 0.5 else int(max(min_speed, speed * dist[n] / longest))   # 거리 비율만큼 느리게
            want[n] = v
            self.writer_vel.addParam(self.calib[n]["id"], [v & 0xFF, (v >> 8) & 0xFF])
        self.writer_vel.txPacket()                          # 속도 먼저 보내고
        fixed = []                                          # 속도가 실제로 들어갔는지 다시 읽어서 확인
        for n in self.names:
            i = self.calib[n]["id"]
            got, comm, _ = self.packet.read2ByteTxRx(self.port, i, ADDR_GOAL_VELOCITY)
            if comm != scs.COMM_SUCCESS or got != want[n]:  # 안 들어갔으면 이 관절만 다시 씀
                self.packet.write2ByteTxRx(self.port, i, ADDR_GOAL_VELOCITY, want[n])
                fixed.append(f"{n} {got if comm == scs.COMM_SUCCESS else '읽기 실패'}→{want[n]}")
        if fixed:
            print(f"  ⚠️ 속도가 안 들어가서 다시 씀 : {', '.join(fixed)}")
        self.write()                                        # 목표 위치 보냄

    def setup(self):
        now = self.read_deg()
        if now is None:
            raise RuntimeError("관절 읽기 실패")
        for n in self.names:
            i = self.calib[n]["id"]
            self.packet.write1ByteTxRx(self.port, i, ADDR_ACCELERATION, ACCEL)        # 가속도
            self.packet.write2ByteTxRx(self.port, i, ADDR_GOAL_VELOCITY, SPEED)       # 속도
            self.packet.write2ByteTxRx(self.port, i, ADDR_TORQUE_LIMIT, TORQUE_LIMIT) # 토크 제한
        self.goal = now                                     # 지금 위치를 목표로
        self.write()                                        # → 토크 켜는 순간 튀지 않게
        for n in self.names:
            self.packet.write1ByteTxRx(self.port, self.calib[n]["id"], ADDR_TORQUE_ENABLE, 1)   # 토크 ON

    def set_torque_limit(self, value):
        for n in self.names:
            self.packet.write2ByteTxRx(self.port, self.calib[n]["id"], ADDR_TORQUE_LIMIT, value)

    def wait(self, timeout=5.0, tol=ARRIVE_TOL, stall_ok=None):
        stall_ok = 2 * tol if stall_ok is None else stall_ok   # 멈췄을 때 허용 오차 (기본 9°)
        t0, prev, still, err = time.time(), None, 0, {}
        while time.time() - t0 < timeout:
            now = self.read_deg()
            if now is None:
                time.sleep(0.03)
                continue
            err = {n: abs(now[n] - self.clamped(n)) for n in self.names}   # 관절마다 남은 오차
            if all(e < tol for e in err.values()):
                return True                                 # 전부 4.5° 안 → 도착
            still = still + 1 if prev and all(abs(now[n] - prev[n]) < 0.2 for n in self.names) else 0   # 안 움직인 횟수
            if still >= 8 and max(err.values()) < stall_ok: # 약 0.25초 멈춤 + 오차 9° 안 → 도착으로 봄
                print("  (멈춘 위치 오차 :", {n: round(e, 1) for n, e in err.items() if e >= tol}, "°)")
                return True
            prev = now
            time.sleep(0.03)
        print(f"  도착 실패, 남은 오차 : { {n: round(e, 1) for n, e in err.items()} } °")
        return False                                        # 시간 초과

    def hold(self):
        now = self.read_deg()
        if now:
            self.goal = now                                 # 지금 위치를 목표로 → 그 자리에 멈춤
            self.write()

    def close(self):
        self.port.closePort()                               # 포트만 닫음 (토크는 켜진 채 → 자세 유지)


def load_home(arm):
    """calibration/home_pose.json (서보 원시값) → 관절 이름 → 각도"""
    home_raw = json.loads(HOME_FILE.read_text())
    return {n: raw_to_deg(home_raw[n]) for n in arm.names}


def go_home(arm, home, timeout=8.0, min_speed=MIN_SPEED, stall_ok=None):
    """초기 자세로 (모든 관절이 같이 출발해서 같이 도착) → 도착 여부
    기본값 = 이전 auto.py 의 처음 이동과 같음.  집기 뒤 돌아올 때는 이전 go_home 처럼
    min_speed=FAST_MIN_SPEED, stall_ok=HOME_STALL_OK, timeout=4.0 으로 부르면 됨"""
    arm.set_torque_limit(ARM_TORQUE)
    arm.goal = dict(home)
    arm.write_smooth(HOME_SPEED, min_speed)
    return arm.wait(timeout=timeout, stall_ok=stall_ok)


def idle(arm, monitor, state, vision=None):
    """Ctrl+C 까지 대기 : 관절을 읽어서 웹 화면에 보이게 + 검출 결과가 바뀌면 터미널에 출력"""
    monitor.state = state
    last_key, t_print = None, 0.0
    while True:
        arm.read_deg()
        if vision is not None and vision.error is None and time.time() - t_print >= PRINT_MIN_SEC:
            objects = vision.latest()[2]
            key = tuple((o["cls"], None if o["down"] is None else round(o["down"] / 10)) for o in objects)
            if key != last_key:                             # 개수·클래스·높이(10mm 단위)가 바뀌었을 때만
                print(f"👁 {describe(objects)}")
                last_key, t_print = key, time.time()
        time.sleep(IDLE_READ_SEC)


# ---------------- 실행 ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true", help="팔에 아무 명령도 안 보냄 (관절 읽기 + 화면만)")
    ap.add_argument("--no-seg", action="store_true", help="instance segmentation 없이 카메라 영상만")
    ap.add_argument("--home", action="store_true", help="예전 동작 : 초기 자세로 가서 대기 (분류 안 함)")
    ap.add_argument("--max", type=int, default=0, help="자동 분류 : 이만큼 분류하면 멈춤 (0 = 계속)")
    ap.add_argument("--dist", type=float, default=150.0, help="자동 분류 : 정중앙 자세에서 카메라 ~ 물체 윗면 거리 (mm)")
    ap.add_argument("--test-zones", action="store_true", help="분류 구역 확인 : 왼쪽·오른쪽 구역 위로 가서 멈춰 보기 (놓지 않음)")
    args = ap.parse_args()

    if args.test_zones:
        import sorter
        sorter.test_zones(args)
        sys.exit(0)

    if not args.view and not args.home and not args.no_seg:
        import sorter                                       # 자동 분류 (sorter.py) — auto 는 모듈로 다시 불러짐 (설정·클래스만 있어서 괜찮음)
        sorter.run(args)
        sys.exit(0)

    import geometry                                         # (auto 를 다시 불러오지만 설정·클래스만 있어서 괜찮음)
    calib = geometry.Calibration.load()                     # 카메라 → 로봇 보정 (있으면 높이 지도)
    camera = D405Thread()
    streamer = Streamer(PORT, ("color", "depth", "height") if calib and not args.no_seg else ("color", "depth"))
    arm = Arm()
    vision = None if args.no_seg else Vision(camera, arm)
    monitor = Monitor(camera, streamer, arm, vision)
    if calib and vision is not None:
        import heightmap
        monitor.heightview = heightmap.HeightView(calib, camera)
        print(f"높이 지도 : 보정 점 {calib.info.get('n_points')}개, 오차 RMS {calib.info.get('rms_mm')} mm")
    print(f"브라우저에서 http://<Orin IP>:{PORT} 로 확인 (Ctrl+C로 종료)")
    print(f"보정 파일 : {CALIB_DIR}  (카메라 기울기 보정 {CAM_PITCH_OFFSET:+.2f}°)")

    moved = False                                           # 팔에 명령을 보냈는지 (끝날 때 hold 할지)
    try:
        if args.view:
            print("👀 보기 모드 : 팔에는 아무 명령도 보내지 않음")
            idle(arm, monitor, "VIEW (no command)", vision)

        # ---------- 초기 자세로 ----------
        home = load_home(arm)
        arm.setup()                                         # 지금 자세 그대로 토크 ON (튀지 않게)
        moved = True
        arm.set_torque_limit(ARM_TORQUE)
        for s in range(int(START_DELAY), 0, -1):
            monitor.state = f"HOME in {s}s"
            print(f"  {s}초 뒤 초기 자세로 이동 … (팔 주변 비우기, 멈추려면 Ctrl+C)")
            t_end = time.time() + 1.0
            while time.time() < t_end:                      # 기다리는 동안에도 관절 값 갱신
                arm.read_deg()
                time.sleep(IDLE_READ_SEC)
        monitor.state = "MOVING HOME"
        if not go_home(arm, home):
            raise RuntimeError("초기 자세 도착 실패")
        g = pitch_of(arm.goal)                              # 목표 기준 (제어 코드가 쓰는 값)
        j = arm.read_deg()
        rtxt = "" if j is None else f" | 읽은 값 기준 {pitch_of(j):.2f}° (카메라 {pitch_of(j) + CAM_PITCH_OFFSET_READ:.2f}°)"
        print(f"🏠 초기 자세 도착 | 그리퍼 끝 {tip_z(arm.goal['shoulder_lift'], arm.goal['elbow_flex'], g):.0f}mm"
              f" | 그리퍼 기울기 {g:.2f}° (카메라 {g + CAM_PITCH_OFFSET:.2f}°){rtxt}")
        idle(arm, monitor, "HOME", vision)
    except KeyboardInterrupt:
        print("\n⏹ 멈춤 (Ctrl+C)")
    finally:
        if moved and arm.goal is not None:
            arm.hold()                                      # 지금 자리에 멈춤 (토크는 켜둔 채)
        monitor.stop()
        if vision is not None:
            vision.stop()
        arm.close()
        camera.stop()
        streamer.close()
