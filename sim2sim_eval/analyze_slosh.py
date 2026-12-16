"""Summarise eval_slosh.py: does the policy calm the floating tag down (live) or stir the water up, vs blind / rigid?
Usage: python analyze_slosh.py episodes.jsonl OUT_DIR"""
import json, sys, os
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
out_dir = sys.argv[2]; os.makedirs(out_dir, exist_ok=True)
W = 0.5  # window length [s]
EV = {"start": 7.0, "push": 4.0}
by = defaultdict(list)
for r in rows:
    by[(r["variant"], r["scen"])].append(r)


def seg(r, key, t0, t1):
    w = np.array(r["win"][key]); a, b = int(t0 / W), int(t1 / W)
    return float(np.sqrt(np.mean(w[a:b] ** 2))) if b > a and len(w) >= b else np.nan


def summ(v, sc):
    E = by.get((v, sc), [])
    if not E: return None
    ev = EV[sc]; T = max(len(r["win"]["tag_tilt"]) for r in E) * W
    f = lambda key, t0, t1: np.nanmedian([seg(r, key, t0, t1) for r in E])
    late_tag = [seg(r, "tag_tilt", T - 3, T) for r in E]
    s = dict(n=len(E), ok=sum(r["success"] for r in E),
             quiet_tag=f("tag_tilt", 2.5, 3.0 if sc == "start" else 4.0), quiet_tray=f("tray_w", 2.5, 3.0 if sc == "start" else 4.0),
             early_tag=f("tag_tilt", ev, ev + 2), late_tag=float(np.nanmedian(late_tag)),
             early_tray=f("tray_w", ev, ev + 2), late_tray=f("tray_w", T - 3, T), late_arm=f("arm_v", T - 3, T),
             settled=float(np.mean([x < 3.0 for x in late_tag])),
             Amax=float(np.median([r["A_max_mm"] for r in E])))
    if "vis_frac" in E[0]:
        for fb in ("0.02", "0.03"):
            s[f"vis{fb}"] = float(np.median([r["vis_frac"][fb] for r in E]))
            s[f"spill{fb}"] = float(np.mean([r["spill"][fb] for r in E]))
        s["f_hz"] = E[0]["f_hz"]; s["m_water"] = E[0]["m_water"]
    return s


vs = sorted({r["variant"] for r in rows}, key=lambda v: (v != "rigid", v.split("_")[0] if v != "rigid" else "", int(v.split("_")[1][1:]) if v != "rigid" else 0, v))
lines = []
for sc in ("start", "push"):
    lines.append(f"\n### {sc}  (event = {'stop after 4 s walking' if sc == 'start' else '0.4 m/s push'} at t={EV[sc]:.0f} s; water released at 2 s)\n")
    lines.append("| 통 지름 / 감쇠 | 정책 입력 | 성공 | 정지 중 태그 기울기 | 사건 직후 2 s 태그 | **마지막 3 s 태그** | 진정(<3°) 비율 | 사건 직후 트레이 각속도 | **마지막 3 s 트레이 각속도** | 최대 파고 | 카메라 가시(여유 2/3 cm) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for v in vs:
        s = summ(v, sc)
        if s is None: continue
        if v == "rigid":
            name, arm = "단단한 컵 (현재)", "—"
        else:
            D, z, arm = v.split("_"); name = f"{int(D[1:]) / 10:g} cm, ζ {int(z[1:])}% ({s['f_hz']:.1f} Hz)"
            arm = {"live": "떠 있는 태그", "blind": "통에 고정된 태그"}[arm]
        vis = f"{100 * s['vis0.02']:.0f}% / {100 * s['vis0.03']:.0f}%" if "vis0.02" in s else "—"
        lines.append(f"| {name} | {arm} | {s['ok']}/{s['n']} | {s['quiet_tag']:.1f}° | {s['early_tag']:.1f}° | **{s['late_tag']:.1f}°** | {100 * s['settled']:.0f}% | "
                     f"{s['early_tray']:.0f}°/s | **{s['late_tray']:.0f}°/s** | {s['Amax']:.0f} mm | {vis} |")
open(os.path.join(out_dir, "slosh_tables.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- figure: median envelope over time, live vs blind, per damping (start scenario, one diameter per row)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
diams = sorted({v.split("_")[0] for v in vs if v != "rigid"}, key=lambda s: int(s[1:]))
zetas = sorted({int(v.split("_")[1][1:]) for v in vs if v != "rigid"})
for sc in ("start", "push"):
    for key, ylab, fname in (("tag_tilt", "tag tilt (deg, 0.5 s RMS)", "tag"), ("tray_w", "tray angular speed (deg/s, 0.5 s RMS)", "tray")):
        fig, axes = plt.subplots(len(diams), len(zetas), figsize=(3.2 * len(zetas), 2.5 * len(diams)), sharex=True, sharey=True)
        for i, D in enumerate(diams):
            for j, z in enumerate(zetas):
                ax = axes[i, j]
                for arm, col, lab in (("blind", ORANGE, "tag fixed to container"), ("live", BLUE, "floating tag (policy sees it)")):
                    E = by.get((f"{D}_z{z}_{arm}", sc), [])
                    if not E: continue
                    n = min(len(r["win"][key]) for r in E); Y = np.array([r["win"][key][:n] for r in E])
                    t = (np.arange(n) + 0.5) * W
                    ax.fill_between(t, np.percentile(Y, 25, 0), np.percentile(Y, 75, 0), color=col, alpha=0.15, lw=0)
                    ax.plot(t, np.median(Y, 0), color=col, lw=2, label=lab)
                E = by.get(("rigid", sc), [])
                if E:
                    n = min(len(r["win"][key]) for r in E); Y = np.array([r["win"][key][:n] for r in E])
                    ax.plot((np.arange(n) + 0.5) * W, np.median(Y, 0), color=INK2, lw=1.2, ls="--", label="rigid cup (now)")
                ax.axvline(2.0, color=INK2, lw=0.8, ls=":")
                for te in ((3.0, 7.0) if sc == "start" else (4.0,)):
                    ax.axvline(te, color=INK, lw=0.8)
                ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
                for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
                if i == 0: ax.set_title(f"damping ζ = {z}%", fontsize=10, color=INK)
                if j == 0: ax.set_ylabel(f"container Ø {int(D[1:]) / 10:g} cm", fontsize=9, color=INK)
                if i == len(diams) - 1: ax.set_xlabel("time (s)", fontsize=9, color=INK)
        h, l = axes[0, 0].get_legend_handles_labels()
        ev = "walk 3-7 s (solid lines)" if sc == "start" else "push at 4 s (solid line)"
        fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f"{ylab} | {sc}: median and 25-75 % band over 20 seeds; water released at 2 s (dotted), {ev}", y=0.955, fontsize=9, color=INK2)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(os.path.join(out_dir, f"slosh_{sc}_{fname}.png"), dpi=130); plt.close(fig)
print("figures saved")
