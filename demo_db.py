# =====================================================================
# demo_db.py : 키보드 시연 데이터 (demo_data/, demo.py 가 만듦) → 지금 물체에 쓸 집기 값
#   시연 하나 = 정중앙 자세에서 잰 물체 (클래스·높이·짧은 폭·기울기·쌓임) + 사람이 맞춘 집기 (물체 기준 값)
#     물체 기준 값 : along (물체 중심 → 고정 손가락, 닫는 방향 mm)  perp (옆 mm)  below_frac (윗면에서 깊이 / 물체 높이)
#                    pitch (그리퍼 기울기)  axis (닫는 축이 윗면 짧은 축이면 0, 긴 축이면 90)  side (움직이는 손가락 아래/위/수평)  open (벌림 °)
#   예측 : 같은 클래스 시연 중 '비슷한 것' 일수록 큰 가중치 (높이 σ5mm, 짧은 폭 σ5mm, 기울기 σ8°, 쌓임 여부 다르면 ×0.2)
#          → 가중 중간값 (축·손가락 쪽은 가중 투표).  비슷한 것이 모자라면 같은 클래스 전체
#   ⚠️ 성공한 시연만 씀 (그리퍼로 잡혔다고 판정 + [y] 저장).  capstone 기록은 쓰지 않음
#   요약 (Orin Nano) : cd ~/so101_last && python3 demo_db.py
# =====================================================================
import json

import numpy as np

import auto as A

DEMO_DIR = A.ROOT / "demo_data"
SIGMA = {"height": 5.0, "short": 5.0, "tilt": 8.0}
STACK_W = 0.2                    # 쌓임 여부가 다른 시연의 가중치 배율
MIN_W = 1.0                      # 비슷한 시연의 가중치 합이 이보다 작으면 같은 클래스 전체로
_CACHE = {"n": -1, "rows": []}


def load(success_only=True):
    files = sorted((DEMO_DIR / "labels").glob("*.json"))
    if len(files) != _CACHE["n"]:
        _CACHE.update(n=len(files), rows=[json.loads(f.read_text()) for f in files])
    rows = _CACHE["rows"]
    return [r for r in rows if r.get("success")] if success_only else list(rows)


def _wmedian(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2)])


def _vote(labels, w):
    tot = {}
    for s, x in zip(labels, w):
        tot[s] = tot.get(s, 0.0) + float(x)
    s = sum(tot.values()) or 1.0
    return {k: v / s for k, v in tot.items()}


def counts():
    """클래스별 성공 시연 수"""
    out = {}
    for r in load():
        out[r["cls"]] = out.get(r["cls"], 0) + 1
    return out


def max_tilt(cls):
    t = [r["obs"]["tilt"] for r in load() if r["cls"] == cls]
    return max(t) if t else 0.0


def predict(t, cls):
    """t = grasp_calc.observe 결과, cls = 시연을 찾을 클래스 → dict 또는 None (그 클래스 시연이 없음)"""
    rows = [r for r in load() if r["cls"] == cls]
    if not rows:
        return None
    o = [r["obs"] for r in rows]
    w = np.exp(-0.5 * ((np.array([x["height"] for x in o]) - t["height"]) / SIGMA["height"]) ** 2
               - 0.5 * ((np.array([x["short"] for x in o]) - t["short"]) / SIGMA["short"]) ** 2
               - 0.5 * ((np.array([x["tilt"] for x in o]) - t["tilt"]) / SIGMA["tilt"]) ** 2)
    w *= np.where(np.array([x["stacked"] for x in o]) == bool(t["stacked"]), 1.0, STACK_W)
    level = "similar"
    if w.sum() < MIN_W:
        w, level = np.ones(len(rows)), "class"
    g = [r["grasp_obj"] for r in rows]
    order = np.argsort(-w)
    return {
        "along": _wmedian([x["along"] for x in g], w), "perp": _wmedian([x["perp"] for x in g], w),
        "below_frac": _wmedian([x["below_frac"] for x in g], w), "pitch": _wmedian([x["pitch"] for x in g], w),
        "open": _wmedian([x["open"] for x in g], w),
        "axis": _vote([0 if abs(x["axis_rel"]) < 45 else 90 for x in g], w),
        "side": _vote([x["side_name"] for x in g], w),
        "n": len(rows), "wsum": round(float(w.sum()), 2), "level": level,
        "nearest": [rows[i]["id"] for i in order[:3]],
    }


if __name__ == "__main__":
    allr = load(success_only=False)
    print(f"시연 {len(allr)}개 (성공 {sum(bool(r.get('success')) for r in allr)}) : {DEMO_DIR}")
    groups = {}
    for r in allr:
        groups.setdefault((r["cls"], r.get("tag", "")), []).append(r)
    print("| cls | 상황 | 시연 | 성공 | 높이 mm | along mm | 깊이/높이 | pitch | 긴 축 | 움직이는 손가락 아래 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (c, tag), L in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        S = [r for r in L if r.get("success")] or L
        med = lambda f: np.median([f(r) for r in S])
        print(f"| cls{c} | {tag or '-'} | {len(L)} | {sum(bool(r.get('success')) for r in L)} | {med(lambda r: r['obs']['height']):.1f} | "
              f"{med(lambda r: r['grasp_obj']['along']):+.1f} | {med(lambda r: r['grasp_obj']['below_frac']):.2f} | "
              f"{med(lambda r: r['grasp_obj']['pitch']):.0f} | {np.mean([abs(r['grasp_obj']['axis_rel']) >= 45 for r in S]) * 100:.0f}% | "
              f"{np.mean([r['grasp_obj']['side_name'] == 'moving_lower' for r in S]) * 100:.0f}% |")
