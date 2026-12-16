"""Summarize eval_tray_mount.py episodes: success rate (Wilson 95% CI), paired McNemar vs `holder`,
failure types, and secondary metrics. Usage: python analyze_tray_mount.py DIR/episodes.jsonl"""
import json, sys, math
from collections import Counter, defaultdict
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
VAR = ["holder", "holder_fixed", "revo2_urdf", "revo2", "revo2_heavy", "revo2_rest", "revo2_soft", "revo2_palm_wall", "revo2_palm",
       "revo2_open", "revo2_open_up", "revo2_open_clamp"]
NAME = {"holder": "A 기존(거치대, 얹기)", "holder_fixed": "B 거치대+고정", "revo2": "C Revo2 근사박스 0.383kg+고정",
        "revo2_heavy": "D Revo2 근사 0.5kg+고정", "revo2_urdf": "C* Revo2 공식URDF 0.39kg+고정",
        "revo2_rest": "E Revo2 공식URDF+얹기(손바닥 받침)", "revo2_soft": "F Revo2 공식URDF+유연고정",
        "revo2_palm_wall": "H Revo2 손바닥+옆막이(턱 없음)", "revo2_palm": "G Revo2 손바닥만",
        "revo2_open": "P1 양손바닥 펴서 받침(직결, 손목에도 걸침)", "revo2_open_up": "P2 양손바닥 펴서 받침(+21mm 어댑터, 손만)",
        "revo2_open_clamp": "P3 양손바닥 + 트레이 꽉 쥠(유연 고정)"}


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def mcnemar(b, c):  # exact two-sided binomial test on discordant pairs
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


for r in rows:  # older runs labelled a fall with a fixed tray as tray_dropped
    if r["fail"] and r["fail"][0] == "tray_dropped" and r["variant"] in ("holder_fixed", "revo2", "revo2_heavy", "revo2_urdf", "revo2_soft", "revo2_open_clamp"):
        r["fail"] = ["robot_fall", r["fail"][1]]
by = defaultdict(dict)
for r in rows: by[(r["variant"], r["level"])][r["ep"]] = r
out = []
for lvl in [l for l in ("nominal", "hard", "stress") if any(r["level"] == l for r in rows)]:
    out.append(f"\n### {lvl}\n")
    out.append("| 구성 | 성공률 | 95% CI | vs A (A만 성공 / 이것만 성공, p) | 실패 유형 | 컵 기울기 평균 | 트레이 기울기 | 컵 미끄러짐 최대 | 팔 토크 사용률 | 손목 토크 포화 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    base = by[("holder", lvl)]
    for v in VAR:
        e = by.get((v, lvl), {})
        if not e: continue
        n = len(e); k = sum(r["success"] for r in e.values())
        lo, hi = wilson(k, n)
        common = sorted(set(e) & set(base))
        b = sum(base[i]["success"] and not e[i]["success"] for i in common)
        c = sum(e[i]["success"] and not base[i]["success"] for i in common)
        cmp = "—" if v == "holder" else f"{b} / {c}, p={mcnemar(b, c):.3f}"
        fails = Counter(r["fail"][0] for r in e.values() if r["fail"])
        fs = ", ".join(f"{k_}:{v_}" for k_, v_ in fails.most_common()) or "-"
        ok = [r for r in e.values() if r["success"]] or list(e.values())
        out.append(f"| {NAME[v]} | **{100 * k / n:.1f}%** ({k}/{n}) | {lo:.1f}–{hi:.1f} | {cmp} | {fs} | "
                   f"{np.mean([r['cup_tilt_mean'] for r in ok]):.2f}° | {np.mean([r['tray_tilt_mean'] for r in ok]):.2f}° | "
                   f"{100 * np.mean([r['cup_slide_max'] for r in ok]):.1f} cm | {100 * np.mean([r['arm_effort'] for r in ok]):.1f}% | "
                   f"{100 * np.mean([r['wrist_sat_frac'] for r in ok]):.2f}% |")
    # success by cup mass bin
    out.append("\n컵 질량별 성공률:\n")
    bins = [(0.05, 0.3), (0.3, 0.55), (0.55, 0.8)]
    out.append("| 구성 | " + " | ".join(f"{a:.2f}–{b_:.2f} kg" for a, b_ in bins) + " |")
    out.append("|---|" + "---|" * len(bins))
    for v in VAR:
        e = by.get((v, lvl), {})
        if not e: continue
        cells = []
        for a, b_ in bins:
            s = [r["success"] for r in e.values() if a <= r["cup_mass"] < b_]
            cells.append(f"{100 * np.mean(s):.0f}% (n={len(s)})" if s else "-")
        out.append(f"| {NAME[v]} | " + " | ".join(cells) + " |")
print("\n".join(out))
print("\n(성공 지표 열은 성공 에피소드 평균; 성공이 없으면 전체 평균)")
