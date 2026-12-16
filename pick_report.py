# =====================================================================
# pick_report.py : pick_data/log.jsonl → 증명용 표 + 그래프
#   1) 전체 성공률                    → '잘 집는다'
#   2) 조건(tag)별 : 높이·계산한 깊이·성공률, 모드 normal vs fixed_depth   → '깊이를 구별한다'
#   3) 클래스별 : 계산한 깊이·고정 손가락 여유·성공률, 모드 normal vs swap_class   → '클래스를 구별한다'
#   그래프 : pick_data/report_depth.png (물체 높이 → 계산한 집는 깊이, 클래스별 색, 성공 ● 실패 ×)
#   실행 (Orin Nano) : cd ~/so101_last && python3 pick_report.py
# =====================================================================
import json
import math
from collections import defaultdict

import auto as A

LOG = A.ROOT / "pick_data" / "log.jsonl"
NAMES = {0: "beige block", 1: "green adapter"}


def wilson(k, n, z=1.96):
    """성공 k / n 의 95% 신뢰구간 (%)"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def table(rows, keys, title):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r.get(k) for k in keys)].append(r)
    print(f"\n## {title}")
    print(f"| {' | '.join(keys)} | 시도 | 성공 | 성공률 (95% 구간) | 평균 높이 mm | 평균 집는 깊이 mm | 평균 고정 손가락 여유 mm |")
    print("|" + "---|" * (len(keys) + 6))
    for key in sorted(g, key=lambda x: tuple(str(v) for v in x)):
        L = g[key]
        n, k = len(L), sum(r["success"] for r in L)
        lo, hi = wilson(k, n)
        mh = sum(r["height"] for r in L) / n
        mb = sum(r["below"] for r in L) / n
        ma = sum(r["along"] for r in L) / n
        name = [f"cls{v} {NAMES.get(v, '')}" if kk == "cls" else (v if v != "" else "-") for kk, v in zip(keys, key)]
        print(f"| {' | '.join(map(str, name))} | {n} | {k} | {100 * k / n:.0f}% ({lo:.0f}~{hi:.0f}%) | {mh:.1f} | -{mb:.1f} | {ma:.1f} |")


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib 이 없어서 그래프는 건너뜀)")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    colors = {0: "#c8a165", 1: "#2a9d6f"}
    for cls in sorted({r["cls"] for r in rows}):
        for ok, mk in ((True, "o"), (False, "x")):
            L = [r for r in rows if r["cls"] == cls and r["success"] == ok and r["mode"] == "normal"]
            if L:
                ax.scatter([r["height"] for r in L], [-r["below"] for r in L], c=colors.get(cls, "gray"), marker=mk, s=36,
                           label=f"cls{cls} {NAMES.get(cls, '')} {'success' if ok else 'fail'}")
    ax.set_xlabel("object height above support (mm)")
    ax.set_ylabel("grasp depth from top (mm)")
    ax.set_title("Computed grasp depth by height and class (mode normal)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    print(f"\n그래프 : {path}")


if __name__ == "__main__":
    if not LOG.exists():
        raise SystemExit(f"기록이 없음 : {LOG}")
    rows = [json.loads(s) for s in LOG.read_text(encoding="utf-8").splitlines() if s.strip()]
    n, k = len(rows), sum(r["success"] for r in rows)
    lo, hi = wilson(k, n)
    print(f"# 집기 기록 {n}번 : 성공 {k}번 = {100 * k / max(n, 1):.0f}% (95% 구간 {lo:.0f}~{hi:.0f}%)")
    res = defaultdict(int)
    for r in rows:
        res[r["result"]] += 1
    print("결과 종류 :", dict(res))
    table(rows, ["mode"], "1) 모드별 (normal = 계산 켬)")
    table(rows, ["mode", "tag"], "2) 깊이 : 조건(tag)별 — normal vs fixed_depth")
    table(rows, ["mode", "cls"], "3) 클래스 : normal vs swap_class")
    table(rows, ["mode", "cls", "tag"], "전체 (모드 × 클래스 × 조건)")
    plot(rows, LOG.parent / "report_depth.png")
