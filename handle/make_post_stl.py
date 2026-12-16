"""Printable STL + dimensioned drawing of the post handle checked in eval/post_contact.py.

One part per hand (mirror images). Units mm. Part frame: origin = post axis on the tray top, x = forward (away from the
robot), y = outward (away from the tray centre; left hand +y), z = up.
    PYTHONPATH=<dir with trimesh+manifold3d> python make_post_stl.py      -> eval/handle_stl/post_handle_{left,right}.stl, post_handle_drawing.{png,pdf}
"""
import os
import sys

import numpy as np
import trimesh
from trimesh.creation import box, cylinder

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "handle_stl")
# ---- same numbers as post_contact.py (mm) ----
POST_R = 14.0
SLOT_H = 38.5                 # half height of the hand slot
PLINTH = 40.0
PC = PLINTH + SLOT_H          # hand axis above the tray top
BASE_R, BASE_C = 40.0, (-24.0, 14.0)
RAMP = 10.0                   # deg, base top rises toward the wrist (-x); pivot at x = 0
CAP_R, CAP_C, CAP_T, CAP_TILT = 26.0, (22.0, 0.0), 8.0, 12.0
BOSS_R, BOSS_C, BOSS_T = 18.0, (8.0, 0.0), 5.0      # stiffener on top of the cap/post joint (not touched by the hand)
HOLES = [(-24 + 26 * np.cos(a), 14 + 26 * np.sin(a)) for a in np.radians([30, 150, 270])]   # 3 x pilot for M4 from under the tray
HOLE_D, HOLE_L = 3.4, 18.0
CHAMFER = 5.0                 # lead-in on the outer upper edge of the base
TRAY = dict(w=470.0, d=350.0, rim=30.0, post_back=75.0, post_y=148.2)


def cyl(r, z0, z1, x=0.0, y=0.0, n=128):
    c = cylinder(radius=r, height=z1 - z0, sections=n)
    c.apply_translation([x, y, (z0 + z1) / 2])
    return c


def part(out=1):
    z_cap = PC + SLOT_H                                    # cap underside on the post axis
    # base: drum cut by the sloped plane z = PLINTH - tan(RAMP) * x
    drum = cyl(BASE_R, 0, 70, BASE_C[0], BASE_C[1])
    cut = box(extents=[400, 400, 100])
    cut.apply_translation([0, 0, 50])                      # occupies z 0..100, to be removed above the plane
    T = trimesh.transformations.rotation_matrix(np.radians(RAMP), [0, 1, 0])   # +x side down, -x side up
    cut.apply_transform(T)
    cut.apply_translation([0, 0, PLINTH])
    base = trimesh.boolean.difference([drum, cut], engine="manifold")
    # lead-in chamfer on the outer upper edge of the base (the hand slides in from +y)
    n = np.array([np.tan(np.radians(RAMP)), 1.0, 1.0])
    n /= np.linalg.norm(n)
    ch = box(extents=[400, 400, 100])
    ch.apply_translation([0, 0, 50])
    ch.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], n))
    ch.apply_translation([0, BASE_C[1] + BASE_R - CHAMFER, PLINTH])
    base = trimesh.boolean.difference([base, ch], engine="manifold")
    post = cyl(POST_R, 0, z_cap + CAP_T + BOSS_T)
    cap = cyl(CAP_R, 0, CAP_T)
    cap.apply_transform(trimesh.transformations.rotation_matrix(np.radians(CAP_TILT), [1, 0, 0]))   # outer (+y) side up
    cap.apply_translation([CAP_C[0], CAP_C[1], z_cap + np.tan(np.radians(CAP_TILT)) * CAP_C[1]])
    boss = cyl(BOSS_R, z_cap + CAP_T - 2.0, z_cap + CAP_T + BOSS_T, BOSS_C[0], BOSS_C[1])
    m = trimesh.boolean.union([base, post, cap, boss], engine="manifold")
    holes = [cyl(HOLE_D / 2, -1, HOLE_L, x, y, 32) for x, y in HOLES]
    m = trimesh.boolean.difference([m] + holes, engine="manifold")
    if out < 0:
        m.apply_scale([1, -1, 1])
        m.invert()
    return m


def drawing(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Circle, Rectangle, Polygon
    fp = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    t10, t12 = np.tan(np.radians(RAMP)), np.tan(np.radians(CAP_TILT))
    z_cap = PC + SLOT_H
    zb = lambda x: PLINTH - t10 * x
    top = z_cap + CAP_T + BOSS_T
    fig = plt.figure(figsize=(16.5, 11.7))
    ink, dim = "#1a1a1a", "#b3261e"

    def dimh(ax, x0, x1, y, txt, off=4):
        ax.annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="<->", color=dim, lw=0.8))
        ax.text((x0 + x1) / 2, y + off, txt, color=dim, ha="center", va="bottom" if off > 0 else "top", fontsize=9)

    def dimv(ax, x, y0, y1, txt, off=3):
        ax.annotate("", (x, y0), (x, y1), arrowprops=dict(arrowstyle="<->", color=dim, lw=0.8))
        ax.text(x + off, (y0 + y1) / 2, txt, color=dim, ha="left" if off > 0 else "right", va="center", fontsize=9)

    # --- side view (x-z), seen from outside (+y) ---
    ax = fig.add_axes([0.04, 0.42, 0.30, 0.52])
    ax.set_title("측면도 (바깥쪽에서 봄)   ← 로봇 쪽 / 앞쪽 →", fontsize=11)
    xa, xb = BASE_C[0] - BASE_R, BASE_C[0] + BASE_R
    ax.add_patch(Polygon([(xa, 0), (xb, 0), (xb, zb(xb)), (xa, zb(xa))], fc="#f3b061", ec=ink))
    ax.add_patch(Rectangle((-POST_R, 0), 2 * POST_R, top, fc="#f3b061", ec=ink, alpha=0.9))
    ax.add_patch(Rectangle((CAP_C[0] - CAP_R, z_cap), 2 * CAP_R, CAP_T + t12 * 2 * CAP_R * 0, fc="#e89a3c", ec=ink))
    ax.add_patch(Rectangle((BOSS_C[0] - BOSS_R, z_cap + CAP_T), 2 * BOSS_R, BOSS_T, fc="#e89a3c", ec=ink))
    ax.plot([-90, 70], [0, 0], color="#7a5a35", lw=3)
    ax.text(62, -6, "쟁반 윗면", fontsize=8, color="#7a5a35", ha="right")
    ax.plot([-80, 60], [PC, PC], color="#3a6ea5", lw=0.7, ls="-.")
    ax.text(60, PC - 7, "손 중심축", color="#3a6ea5", fontsize=8, ha="right")
    dimv(ax, xb + 10, 0, zb(xb), f"{zb(xb):.1f}")
    dimv(ax, xa - 6, 0, zb(xa), f"{zb(xa):.1f}", off=-3)
    dimv(ax, 58, 0, z_cap, f"{z_cap:.1f} (캡 밑면, 기둥 축 위치)")
    dimv(ax, -40, PLINTH, z_cap, f"{z_cap - PLINTH:.0f}\n(손 들어가는 틈)", off=-3)
    dimv(ax, -78, 0, top, f"{top:.1f}", off=-3)
    dimh(ax, -POST_R, POST_R, 62, f"Ø{2 * POST_R:.0f}")
    dimh(ax, CAP_C[0] - CAP_R, CAP_C[0] + CAP_R, top + 6, f"Ø{2 * CAP_R:.0f} (중심이 기둥보다 {CAP_C[0]:.0f} 앞)")
    dimh(ax, xa, xb, -12, f"Ø{2 * BASE_R:.0f} (중심이 기둥보다 {-BASE_C[0]:.0f} 뒤)", off=-3)
    ax.text(-52, zb(-52) + 3, f"윗면 경사 {RAMP:.0f}°", fontsize=9, color=dim, rotation=-RAMP)
    ax.text(xa + 2, 8, f"x=0에서 높이 {PLINTH:.0f}", fontsize=8)
    ax.set_xlim(-110, 110); ax.set_ylim(-28, top + 20); ax.set_aspect("equal"); ax.axis("off")

    # --- front view (y-z), seen from the front (+x), left-hand part ---
    ax = fig.add_axes([0.36, 0.42, 0.28, 0.52])
    ax.set_title("정면도 (앞에서 봄, 왼손용)   ← 쟁반 중심 / 바깥쪽 →", fontsize=11)
    ya, yb = BASE_C[1] - BASE_R, BASE_C[1] + BASE_R
    ax.add_patch(Polygon([(ya, 0), (yb, 0), (yb, PLINTH + 4 - CHAMFER), (yb - CHAMFER, PLINTH + 4), (ya, PLINTH + 4)], fc="#f3b061", ec=ink))
    ax.add_patch(Rectangle((-POST_R, 0), 2 * POST_R, top, fc="#f3b061", ec=ink, alpha=0.9))
    c0, c1 = -CAP_R, CAP_R
    ax.add_patch(Polygon([(c0, z_cap + t12 * c0), (c1, z_cap + t12 * c1), (c1, z_cap + t12 * c1 + CAP_T), (c0, z_cap + t12 * c0 + CAP_T)], fc="#e89a3c", ec=ink))
    ax.plot([-70, 80], [0, 0], color="#7a5a35", lw=3)
    ax.annotate("손이 들어오는 방향", (34, PC), (86, PC), arrowprops=dict(arrowstyle="->", color="#3a6ea5", lw=1.5), color="#3a6ea5", fontsize=9, va="center", ha="center")
    ax.text(c1 + 3, z_cap + t12 * c1 + 10, f"캡 밑면 경사 {CAP_TILT:.0f}°\n(바깥쪽이 높음)", fontsize=9, color=dim)
    dimh(ax, ya, yb, -12, f"받침 중심이 기둥보다 {BASE_C[1]:.0f} 바깥", off=-3)
    dimv(ax, c0 - 8, z_cap + t12 * c0, z_cap + t12 * c0 + CAP_T, f"{CAP_T:.0f}", off=-3)
    ax.text(yb - 2, PLINTH + 9, f"모서리 {CHAMFER:.0f} 모따기", fontsize=8, color=dim, ha="right")
    ax.set_xlim(-90, 110); ax.set_ylim(-28, top + 20); ax.set_aspect("equal"); ax.axis("off")

    # --- top view (x-y) ---
    ax = fig.add_axes([0.66, 0.42, 0.32, 0.52])
    ax.set_title("평면도 (위에서 봄, 왼손용)", fontsize=11)
    ax.add_patch(Circle(BASE_C, BASE_R, fc="#f6c98f", ec=ink))
    ax.add_patch(Circle(CAP_C, CAP_R, fc="#e89a3c", ec=ink, alpha=0.85))
    ax.add_patch(Circle((0, 0), POST_R, fc="#f3b061", ec=ink))
    for x, y in HOLES:
        ax.add_patch(Circle((x, y), HOLE_D / 2, fc="white", ec=ink))
    ax.plot([-75, 60], [0, 0], color=ink, lw=0.4, ls="-."); ax.plot([0, 0], [-40, 65], color=ink, lw=0.4, ls="-.")
    ax.annotate("앞 (x)", (58, 0), (40, 6), fontsize=9); ax.annotate("바깥 (y)", (0, 62), (3, 58), fontsize=9)
    ax.text(-5, -34, f"밑면 구멍 3 × Ø{HOLE_D} 깊이 {HOLE_L:.0f}\n(쟁반 밑에서 M4 나사, 피치원 Ø52)", fontsize=8, ha="center", va="top")
    ax.set_xlim(-80, 70); ax.set_ylim(-60, 75); ax.set_aspect("equal"); ax.axis("off")

    # --- tray layout ---
    ax = fig.add_axes([0.04, 0.03, 0.52, 0.36])
    ax.set_title("쟁반 위 배치 (위에서 봄, 아래쪽이 로봇)", fontsize=11)
    w, dd, rim = TRAY["w"], TRAY["d"], TRAY["rim"]
    ax.add_patch(Rectangle((-w / 2, -dd / 2), w, dd, fc="#caa26e", ec=ink))
    ax.add_patch(Rectangle((-w / 2 + rim, -dd / 2 + rim), w - 2 * rim, dd - 2 * rim, fc="#e2c08f", ec=ink, lw=0.6))
    px = -TRAY["post_back"]
    for sg in (1, -1):
        py = sg * TRAY["post_y"]
        ax.add_patch(Circle((py + sg * BASE_C[1], px + BASE_C[0]), BASE_R, fc="#f6c98f", ec=ink))
        ax.add_patch(Circle((py, px + CAP_C[0]), CAP_R, fc="#e89a3c", ec=ink, alpha=0.85))
        ax.add_patch(Circle((py, px), POST_R, fc="#f3b061", ec=ink))
    ax.add_patch(Rectangle((-108, px + BASE_C[0] + BASE_R - 60, ), 216, dd / 2 - rim - (px + BASE_C[0] + BASE_R - 60), fc="#7fbf7f", ec="none", alpha=0.35))
    ax.text(0, 60, "물체 놓는 자리", ha="center", fontsize=10, color="#2d6b2d")
    dimh(ax, -TRAY["post_y"], TRAY["post_y"], px - 62, f"기둥 축 간격 {2 * TRAY['post_y']:.0f}", off=-4)
    dimh(ax, TRAY["post_y"], w / 2, px + 50, f"{w / 2 - TRAY['post_y']:.0f}")
    dimv(ax, -w / 2 - 12, -dd / 2, px, f"{dd / 2 + px:.0f}", off=-4)
    dimh(ax, -w / 2, w / 2, dd / 2 + 6, f"{w:.0f}")
    dimv(ax, w / 2 + 10, -dd / 2, dd / 2, f"{dd:.0f}")
    ax.set_xlim(-w / 2 - 60, w / 2 + 60); ax.set_ylim(-dd / 2 - 40, dd / 2 + 35); ax.set_aspect("equal"); ax.axis("off")

    ax = fig.add_axes([0.58, 0.03, 0.40, 0.36]); ax.axis("off")
    notes = [
        "기둥 손잡이 (G1 + Revo2 Touch, 쟁반 470 × 350)   단위 mm",
        "",
        "· 왼손용/오른손용은 좌우 대칭 (STL 2개).",
        "· 기둥 Ø28, 손이 들어가는 틈 높이 77 (받침 윗면 ~ 캡 밑면, 기둥 축 기준).",
        f"· 받침 윗면: 앞뒤로 {RAMP:.0f}° 경사 (로봇 쪽이 높음), 기둥 축에서 높이 {PLINTH:.0f}.",
        f"· 캡 밑면: 좌우로 {CAP_TILT:.0f}° 경사 (바깥쪽이 높음) → 손이 들어올 때 위쪽 여유",
        f"  캡 바깥 끝에서 약 {np.tan(np.radians(CAP_TILT)) * CAP_R:.1f}, 접근 시작 위치(45 바깥)에서 약 {np.tan(np.radians(CAP_TILT)) * 59:.0f}.",
        "· 캡은 기둥보다 22 앞: 편 엄지가 캡 뒤로 지나가고, 쥐면 검지 위에 걸림.",
        "· 출력: PETG 권장, 벽 4겹 이상, 채움 40 % 이상, 받침을 바닥에 두고 세워서 출력",
        "  (캡 밑에 서포트). 캡 밑면과 기둥 표면은 사포로 매끈하게.",
        "· 고정: 쟁반 밑에서 M4 × 3 (쟁반에 Ø4.5 구멍). 나사산은 직접 내거나 인서트 사용.",
        "· 치수 가정: 쟁반 테두리 폭 30, Revo2 손 어댑터 두께 약 10.",
        "  실제 쟁반 평평한 면 크기를 재서 배치 치수를 확인할 것.",
    ]
    ax.text(0, 1, "\n".join(notes), va="top", fontsize=10.5, linespacing=1.55)
    fig.savefig(path + ".png", dpi=110)
    fig.savefig(path + ".pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for side, out in (("left", 1), ("right", -1)):
        m = part(out)
        p = os.path.join(OUT, f"post_handle_{side}.stl")
        m.export(p)
        print(p, "watertight", m.is_watertight, "volume cm3", round(abs(m.volume) / 1000, 1), "bounds", m.bounds.round(1).tolist())
    drawing(os.path.join(OUT, "post_handle_drawing"))
