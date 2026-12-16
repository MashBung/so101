# =====================================================================
# heightmap.py : D405 depth → 로봇 좌표 높이 지도 (위에서 내려다본 2.5D)
#   1) depth 픽셀 → 카메라 좌표 3D 점 → 보정 (calibration/cam_to_base.json) 으로 로봇 좌표
#   2) 바닥 (x, y) 을 칸으로 나눠서 칸마다 가장 높은 점의 높이 (z, 책상 = 0 mm) = 높이 지도
#      → 위에서 한 번 보면 보이는 건 윗면뿐이라 3D 복셀과 같은 정보 (가려진 곳은 '모름' = NaN)
#   3) 세그멘테이션 마스크를 같은 방법으로 옮겨서 칸마다 어느 물체인지 (label) 도 같이
#   4) object_crop : top 물체 중심 기준 128 x 128 mm (1mm 칸) → [높이, 타깃 마스크, 다른 물체 마스크]  ← 나중에 모델 입력
#   지도 방향 : 위 = 로봇 앞 (+x),  왼쪽 = 로봇 왼쪽 (+y)  — 로봇 뒤에서 앞을 보는 방향
#   ⚠️ 보정은 wrist_roll 이 보정할 때 (초기 자세) 값일 때만 맞음
# =====================================================================
import cv2
import numpy as np

import auto as A
import geometry as G

AREA_X = (40.0, 320.0)           # 전체 지도 범위 : 로봇 앞쪽 x (mm)
AREA_Y = (-160.0, 160.0)         #                  로봇 좌우 y (mm, + = 왼쪽)
RES = 2.0                        # 전체 지도 한 칸 (mm)
STEP = 2                         # 전체 지도용 depth 는 2 픽셀마다 1 개 (200mm 거리에서 약 0.9mm 간격)
CROP_MM = 128.0                  # top 물체 crop 크기 (mm)
CROP_RES = 1.0                   # crop 한 칸 (mm) → 128 x 128
Z_RANGE = (-30.0, 250.0)         # 이 높이 밖의 점은 노이즈로 버림 (mm)
H_COLOR_MAX = 100.0              # 화면 색 범위 : 0 ~ 100 mm
RING_MM = 8                      # 물체 둘레 이만큼(mm) 의 높이 = 물체를 받치는 면 높이
TOP_LAYER_MM = 10.0              # 맨 윗층 = 마스크 안에서 가장 높은 곳부터 이 두께 (겹친 물체가 마스크 하나로 잡혀도 위 물체만)
STACK_PLATEAU_MM2 = 80.0         # 겹침 판정 : 맨 윗층이 아닌데 받침보다 5mm 넘게 높고 '평평한' 곳 (= 아래 물체 윗면) 이 이 넓이 이상
STACK_PLATEAU_FRAC = 0.10        #             그리고 맨 윗층 넓이의 이 비율 이상
FLAT_SLOPE = 0.35                #   평평함 : 높이 기울기 (mm/mm) 가 이보다 작음. 물체 옆면은 가팔라서 빠짐
                                 #   (블록 하나 297개 실측 : 옆면을 빼면 이런 곳이 최대 8mm² / 높이로만 판단하면 세운 블록이 겹침으로 잘못 나옴)
ROLL_TOL = 2.0                   # wrist_roll 이 보정 때와 이 각도(°) 넘게 다르면 경고
SELF_MM = 115.0                  # 카메라에서 이보다 가까운 점은 로봇 자기 그리퍼 손가락 (약 70~110mm) → 뺌


def cam_points(depth_mm, cam, step=STEP, roi=None, min_depth=0.0):
    """depth → 카메라 좌표 점 (N,3) mm + 픽셀 위치 (v, u).  roi = (x1, y1, x2, y2) 픽셀이면 그 안만
    min_depth : 이보다 가까운 점은 뺌 (초기 자세에서는 SELF_MM = 그리퍼 손가락)"""
    h, w = depth_mm.shape
    x1, y1, x2, y2 = (0, 0, w, h) if roi is None else roi
    vs, us = np.mgrid[y1:y2:step, x1:x2:step]
    d = depth_mm[y1:y2:step, x1:x2:step]
    valid = (d > max(min_depth, 0.0)) & (d < A.MAX_VALID_MM)   # 0 = 측정 실패, 너무 먼 값 = 노이즈, 너무 가까움 = 손가락
    u, v, z = us[valid], vs[valid], d[valid]
    P = np.stack([(u - cam.ppx) / cam.fx * z, (v - cam.ppy) / cam.fy * z, z], axis=1).astype(np.float32)
    return P, (v, u)


def point_labels(objects, v, u, n):
    """점마다 어느 물체인지 (-1 = 물체 아님, k = objects[k]).  맨 위 물체를 마지막에 써서 겹치면 위 물체가 이김"""
    lab = np.full(n, -1, np.int16)
    for k in range(len(objects) - 1, -1, -1):
        lab[objects[k]["mask"][v, u]] = k
    return lab


class HeightMap:
    """x_range × y_range (mm) 를 res (mm) 칸으로 나눈 높이 지도
    height : (rows, cols) float32 mm, 모르는 칸 = NaN.   label : (rows, cols) int16, -1 = 물체 아님"""

    def __init__(self, x_range, y_range, res):
        self.x_range, self.y_range, self.res = x_range, y_range, res
        self.rows = int(round((x_range[1] - x_range[0]) / res))
        self.cols = int(round((y_range[1] - y_range[0]) / res))

    def cell(self, x, y):
        """로봇 좌표 (x, y) → (row, col).  위 = +x, 왼쪽 = +y"""
        return (self.x_range[1] - x) / self.res, (self.y_range[1] - y) / self.res

    def xy(self, r, c):
        """칸 (row, col) 의 가운데 → 로봇 좌표 (x, y)"""
        return self.x_range[1] - (r + 0.5) * self.res, self.y_range[1] - (c + 0.5) * self.res

    def build(self, P_b, labels):
        r, c = self.cell(P_b[:, 0], P_b[:, 1])
        r, c = np.floor(r).astype(np.int32), np.floor(c).astype(np.int32)
        z = P_b[:, 2]
        inside = (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols) & (z > Z_RANGE[0]) & (z < Z_RANGE[1])
        r, c, z, lab = r[inside], c[inside], z[inside], labels[inside]
        h = np.full((self.rows, self.cols), -np.inf, np.float32)
        np.maximum.at(h, (r, c), z)                          # 칸마다 가장 높은 점
        top = z >= h[r, c] - 1.0                             # 그 칸의 가장 높은 점 (1mm 안)
        label = np.full((self.rows, self.cols), -1, np.int16)
        label[r[top], c[top]] = lab[top]
        h[~np.isfinite(h)] = np.nan
        self.height, self.label = h, label
        self.fill_small_holes()
        return self

    def fill_small_holes(self):
        """점 간격 때문에 생긴 1칸짜리 빈칸만 이웃 최대값으로 채움 (가려져서 넓게 빈 곳은 그대로 NaN)"""
        valid = np.isfinite(self.height)
        h0 = np.where(valid, self.height, -1e4).astype(np.float32)
        hd = cv2.dilate(h0, np.ones((3, 3), np.uint8))
        n_nb = cv2.filter2D(valid.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
        fill = ~valid & (n_nb >= 5)                          # 이웃 8칸 중 5칸 이상 값이 있을 때만
        self.height[fill] = hd[fill]
        ld = cv2.dilate((self.label + 1).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.int16) - 1
        self.label[fill] = ld[fill]


def object_crop(P_b, labels, target, center_xy, size=CROP_MM, res=CROP_RES):
    """물체 중심 (x, y) 기준 size × size mm 높이 지도 → (HeightMap, 타깃 마스크, 다른 물체 마스크)"""
    half = size / 2
    hm = HeightMap((center_xy[0] - half, center_xy[0] + half), (center_xy[1] - half, center_xy[1] + half), res)
    hm.build(P_b, labels)
    return hm, hm.label == target, (hm.label >= 0) & (hm.label != target)


def target_info(P_b, labels, target, crop, tmask):
    """top 물체 : 윗면 높이, 받치는 면 높이, 내부 중심 추정 (x, y = 맨 윗층 중심, z = 윗면과 받치는 면의 가운데)
    같은 클래스가 겹쳐서 마스크 하나로 잡혀도, 가장 높은 곳부터 TOP_LAYER_MM 두께 (= 맨 위 물체) 만으로 중심을 계산
    → tmask_top (crop 의 맨 윗층 마스크) 도 같이 돌려줌"""
    pts = P_b[labels == target]
    if len(pts) < 30:
        return None
    top_z = float(np.percentile(pts[:, 2], 90))             # 윗면 (튀는 점 몇 개는 무시)
    layer = pts[pts[:, 2] >= top_z - TOP_LAYER_MM]
    if len(layer) < 20:
        layer = pts
    cx, cy = float(np.median(layer[:, 0])), float(np.median(layer[:, 1]))
    h = np.nan_to_num(crop.height, nan=-1e3)
    tm_top = tmask & (h >= top_z - TOP_LAYER_MM)
    if tm_top.sum() < 20:
        tm_top = tmask.copy()
    ring = cv2.dilate(tm_top.astype(np.uint8), np.ones((2 * RING_MM + 1,) * 2, np.uint8)).astype(bool)
    ring &= ~tm_top & np.isfinite(crop.height) & ~((crop.label >= 0) & ~tmask)   # 윗 물체 둘레 (바닥 또는 아래 물체)
    support = float(np.median(crop.height[ring])) if ring.sum() > 20 else 0.0
    hf = np.where(np.isfinite(crop.height), crop.height, support).astype(np.float32)
    slope = np.hypot(cv2.Sobel(hf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(hf, cv2.CV_32F, 0, 1, ksize=3)) / (8.0 * crop.res)
    mid = (h < top_z - TOP_LAYER_MM) & (h > support + 5.0) & (slope < FLAT_SLOPE)
    near = cv2.dilate(tm_top.astype(np.uint8), np.ones((2 * RING_MM + 1,) * 2, np.uint8)).astype(bool)
    other = (crop.label >= 0) & ~tmask                     # 아래 물체가 다른 마스크로 잡힌 경우
    plateau = mid & (tmask | (other & near))
    area = plateau.sum() * crop.res ** 2
    stacked = area >= max(STACK_PLATEAU_MM2, STACK_PLATEAU_FRAC * tm_top.sum() * crop.res ** 2)
    if stacked:                                             # 겹침 : 위 물체를 받치는 건 바닥이 아니라 아래 물체의 평평한 윗면
        support = float(np.median(crop.height[plateau]))
    return {"top_z": top_z, "support_z": support, "height": top_z - support,
            "center": np.array([cx, cy, (top_z + support) / 2]), "n_points": int(len(pts)),
            "tmask_top": tm_top, "stacked": bool(stacked)}


# ---------------- 그리기 ----------------
def colorize(height, h_max=H_COLOR_MAX):
    g = np.clip(np.nan_to_num(height, nan=0.0) / h_max * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
    img[~np.isfinite(height)] = (40, 40, 40)                # 모르는 곳 = 어두운 회색
    return img


def outline(img, mask, color, scale):
    m = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, color, 2)


class HeightView:
    """웹 화면용 : depth + 물체 → [전체 높이 지도 | top 물체 crop] 그림"""
    SCALE = 3                        # 전체 지도 2mm 칸 → 화면 3px
    CROP_SCALE = 2                   # crop 1mm 칸 → 화면 2px

    def __init__(self, calib, cam):
        self.calib, self.cam = calib, cam
        self.home_roll = calib.info.get("home_joints", {}).get("wrist_roll")
        self.last = None             # 마지막 계산 결과 (메인 스레드가 읽어 갈 수 있게)

    def compute(self, depth_mm, objects, joints):
        P_c, (v, u) = cam_points(depth_mm, self.cam, STEP, min_depth=SELF_MM)
        R, t = self.calib.cam_pose(joints)
        P_b = P_c @ R.T.astype(np.float32) + t.astype(np.float32)
        labels = point_labels(objects, v, u, len(P_b))
        hm = HeightMap(AREA_X, AREA_Y, RES).build(P_b, labels)
        free = np.isfinite(hm.height) & (hm.label < 0)
        res = {"hm": hm, "floor_z": float(np.median(hm.height[free])) if free.sum() > 50 else None,
               "cam_xyz": t, "target": None}
        tgt = next((k for k, o in enumerate(objects) if o["top"]), None)
        if tgt is not None:
            # crop 은 1mm 칸이라 물체 주변만 depth 를 촘촘히 (step 1) 다시 씀
            x1, y1, x2, y2 = objects[tgt]["box"].astype(int)
            pad = int(CROP_MM / 2 * self.cam.fx / max(objects[tgt]["depth"] or 200.0, 50.0))
            h, w = depth_mm.shape
            roi = (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))
            Pc2, (v2, u2) = cam_points(depth_mm, self.cam, 1, roi, min_depth=SELF_MM)
            Pb2 = Pc2 @ R.T.astype(np.float32) + t.astype(np.float32)
            lab2 = point_labels(objects, v2, u2, len(Pb2))
            pts = Pb2[lab2 == tgt]
            if len(pts) >= 30:
                center_xy = np.median(pts[:, :2], axis=0)
                crop, tmask, omask = object_crop(Pb2, lab2, tgt, center_xy)
                info = target_info(Pb2, lab2, tgt, crop, tmask)
                if info is not None:
                    info.update(crop=crop, tmask=tmask, omask=omask, crop_center=center_xy, cls=objects[tgt]["cls"])
                    res["target"] = info
        self.last = res
        return res

    def render(self, depth_mm, objects, joints):
        if not joints:
            img = np.zeros((420, 900, 3), np.uint8)
            A.put_text(img, "joints ? (no height map)", (10, 30), 0.7, (255, 255, 255), 2)
            return img
        r = self.compute(depth_mm, objects, joints)
        hm, s = r["hm"], self.SCALE
        img = cv2.resize(colorize(hm.height), (hm.cols * s, hm.rows * s), interpolation=cv2.INTER_NEAREST)
        for k in range(len(objects)):
            outline(img, hm.label == k, (0, 255, 0) if objects[k]["top"] else (255, 255, 255), s)
        # 로봇 방향 표시 + 50mm 눈금
        A.put_text(img, "robot front ^", (img.shape[1] // 2 - 60, 22), 0.55, (255, 255, 255), 1)
        y0 = img.shape[0] - 14
        cv2.line(img, (12, y0), (12 + int(50 / RES * s), y0), (255, 255, 255), 2)
        A.put_text(img, "50mm", (14, y0 - 6), 0.45, (255, 255, 255), 1)
        lines = [f"floor {r['floor_z']:.0f}mm" if r["floor_z"] is not None else "floor ?"]
        if self.home_roll is not None and abs(joints["wrist_roll"] - self.home_roll) > ROLL_TOL:
            lines.append("roll != calib roll -> map is wrong")
        panel = np.zeros((img.shape[0], int(CROP_MM / CROP_RES) * self.CROP_SCALE + 20, 3), np.uint8)
        t = r["target"]
        if t is not None:
            rr, cc = hm.cell(*t["crop_center"])
            half = CROP_MM / 2 / RES * s
            p0 = (int(cc * s - half), int(rr * s - half)); p1 = (int(cc * s + half), int(rr * s + half))
            cv2.rectangle(img, p0, p1, (0, 255, 0), 1)            # crop 영역
            cv2.drawMarker(img, (int(cc * s), int(rr * s)), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
            cs = self.CROP_SCALE
            crop = cv2.resize(colorize(t["crop"].height), None, fx=cs, fy=cs, interpolation=cv2.INTER_NEAREST)
            outline(crop, t["omask"], (255, 255, 255), cs)
            outline(crop, t["tmask"], (0, 255, 0), cs)
            if t.get("stacked"):
                outline(crop, t["tmask_top"], (255, 0, 255), cs)    # 겹침 : 맨 윗층 = 보라
            m = crop.shape[0] // 2
            cv2.drawMarker(crop, (m, m), (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
            panel[10:10 + crop.shape[0], 10:10 + crop.shape[1]] = crop
            c = t["center"]
            info = [f"TOP cls{t['cls']} crop {CROP_MM:.0f}mm" + (" STACKED" if t.get("stacked") else ""),
                    f"top {t['top_z']:.0f}  support {t['support_z']:.0f}",
                    f"height {t['height']:.0f} mm",
                    f"center x {c[0]:.0f} y {c[1]:.0f} z {c[2]:.0f}"]
            y = 10 + crop.shape[0] + 24
            for txt in info:
                A.put_text(panel, txt, (10, y), 0.5, (255, 255, 255), 1)
                y += 22
        else:
            A.put_text(panel, "no top object", (10, 30), 0.6, (255, 255, 255), 1)
        y = 44
        for txt in lines:
            A.put_text(img, txt, (10, y), 0.5, (255, 255, 255), 1)
            y += 20
        return np.hstack([img, panel])
