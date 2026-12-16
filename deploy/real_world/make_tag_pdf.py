"""Generate a printable AprilTag (tag16h5, ID 0) PDF at exact physical size, and verify it.

tag_size (config `camera.tag_size`, 0.05 m) = edge of the BLACK square (outer black border),
NOT including the white margin. This script prints the black square at exactly that size.

Verification (synthetic, no camera needed):
  1. the `apriltag` library used by deploy_real detects family tag16h5, ID 0
  2. pose estimated with tag_size=0.05 recovers the true distance of a rendered view

Usage: python make_tag_pdf.py --out tag16h5_id0_50mm.pdf
"""
import argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="tag16h5_id0_50mm.pdf")
ap.add_argument("--tag_id", type=int, default=0)
ap.add_argument("--size_mm", type=float, default=50.0, help="black square edge length")
ap.add_argument("--copies", type=int, default=4)
ap.add_argument("--dpi", type=int, default=600)
args = ap.parse_args()

aruco = cv2.aruco
D = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_16h5)
cells = 6  # 4x4 data + 1-cell black border on each side
bits = aruco.generateImageMarker(D, args.tag_id, cells, borderBits=1)  # 6x6, one px per cell


def tag_image(px_per_cell, white_cells=1):
    img = cv2.resize(bits, (cells * px_per_cell,) * 2, interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(img, *(white_cells * px_per_cell,) * 4, cv2.BORDER_CONSTANT, value=255)


# ---------------- verification ----------------
import apriltag
det = apriltag.Detector(apriltag.DetectorOptions(families="tag16h5"))
fx = fy = 600.0; W, H = 1280, 960; cx, cy = W / 2, H / 2
from scipy.spatial.transform import Rotation as Rot
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
src_tag = tag_image(40, white_cells=1)  # 8x8 cells, 40 px/cell
n = src_tag.shape[0]; s_m = (args.size_mm / 1000) / cells  # metres per cell
for Z, tilt in ((0.3, 35.0), (0.5, 20.0)):
    R = Rot.from_euler("xy", [tilt, 10.0], degrees=True).as_matrix(); t = np.array([0.02, -0.01, Z])
    # tag-plane coords (metres) of the 4 image corners of src_tag (incl. white border), centred
    half = 4 * s_m
    obj = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]])
    img_pts = (K @ (R @ obj.T + t[:, None])).T; img_pts = img_pts[:, :2] / img_pts[:, 2:]
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), np.float32(img_pts))
    canvas = cv2.warpPerspective(src_tag, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=200)
    r = [d for d in det.detect(canvas) if d.tag_id == args.tag_id]
    assert r, f"tag not detected at Z={Z}"
    pose, _, _ = det.detection_pose(r[0], (fx, fy, cx, cy), tag_size=args.size_mm / 1000)
    d_est, d_true = np.linalg.norm(pose[:3, 3]), np.linalg.norm(t)
    print(f"verify dist={d_true:.3f} m tilt={tilt:.0f}deg -> id={r[0].tag_id} family={r[0].tag_family.decode()} est={d_est:.4f} m")
    assert abs(d_est - d_true) / d_true < 0.03, "tag_size convention mismatch"

# ---------------- printable PDF (A4) ----------------
dpi = args.dpi; mm = dpi / 25.4
page = Image.new("L", (int(210 * mm), int(297 * mm)), 255)
draw = ImageDraw.Draw(page)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", int(3.5 * mm))
except OSError:
    font = ImageFont.load_default()
black_px = args.size_mm * mm
ppc = black_px / cells
tag = Image.fromarray(cv2.resize(tag_image(1, white_cells=0), (int(round(black_px)),) * 2, interpolation=cv2.INTER_NEAREST))
pos = [(30, 30), (115, 30), (30, 120), (115, 120)][: args.copies]
for (xm, ym) in pos:
    x, y = int(xm * mm), int(ym * mm)
    page.paste(tag, (x, y))
    m = int(ppc)  # cut guide one cell outside the black square (white quiet zone)
    draw.rectangle([x - m, y - m, x + tag.width + m, y + tag.height + m], outline=160, width=2)
    draw.text((x, y + tag.height + m + int(2 * mm)),
              f"tag16h5  ID {args.tag_id}  black square {args.size_mm:.0f} mm", fill=0, font=font)
# scale check ruler: 100 mm
y = int(215 * mm); x0 = int(30 * mm); x1 = x0 + int(100 * mm)
draw.line([x0, y, x1, y], fill=0, width=4)
for k in range(11):
    xx = x0 + int(k * 10 * mm); draw.line([xx, y - int(3 * mm), xx, y + int(3 * mm)], fill=0, width=3)
draw.text((x0, y + int(5 * mm)), "Scale check: this line must measure exactly 100 mm. Print at 100% / Actual size (no 'fit to page').",
          fill=0, font=font)
draw.text((x0, y + int(12 * mm)), "Cut along grey line (keep the white margin). Glue flat on the TOP face of the cup, centered.",
          fill=0, font=font)
draw.text((x0, y + int(19 * mm)), "Measure the black square after printing; if not 50 mm, set camera.tag_size to the measured value.",
          fill=0, font=font)
page.save(args.out, "PDF", resolution=dpi)
print("saved", args.out)
