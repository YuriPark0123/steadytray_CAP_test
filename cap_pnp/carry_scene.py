"""Scene for the full chain (one continuous simulation): build_scene's CaP scene, changed to
  - floating pelvis, held by a weld to a mocap body while the CaP program runs (stand-in for the stock locomotion
    controller keeping the robot upright); the weld is switched off when the SteadyTray policy takes over
  - two Revo2 hands, mounted palms facing each other
  - the 470 x 350 mm tray with sloped rim and the two post handles (same geometry as the contact study)
"""
import os, sys, xml.etree.ElementTree as ET
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import carry_config as K          # noqa: E402  (must precede build_scene)
import task_config as C           # noqa: E402
import build_scene as B           # noqa: E402

CON = dict(contype="1", conaffinity="3", condim="4", friction="0.8 0.02 0.001", solref="0.004 1", solimp="0.95 0.99 0.001")


def _cyl(parent, name, p0, p1, r, mass, rgba="0.95 0.55 0.1 1"):
    ET.SubElement(parent, "geom", name=name, type="cylinder", fromto=" ".join(f"{v:.5f}" for v in (*p0, *p1)),
                  size=f"{r}", mass=f"{mass}", rgba=rgba, **CON)


def handle(tray, side, top):
    """One post handle; `top` = z of the tray top in the tray body frame."""
    out = 1.0 if side == "left" else -1.0
    ox, oy, oz = K.POST_XY[0], out * K.POST_XY[1], top + K.PC         # post axis at the hand-axis height
    zc = oz + K.SLOT_H                                                # cap underside on the post axis
    _cyl(tray, f"{side}_post", (ox, oy, top), (ox, oy, zc + K.CAP_T), K.POST_R, 0.03)
    bx, by = ox + K.BASE_C[0], oy + out * K.BASE_C[1]
    zt = oz - K.SLOT_H + np.tan(K.RAMP) * (0.0 - K.BASE_C[0])         # base top at its centre (ramp pivots at the post)
    n = np.array([np.tan(K.RAMP), 0.0, 1.0]); n /= np.linalg.norm(n)
    p1 = np.array([bx, by, zt]); p0 = p1 - 0.016 * n
    _cyl(tray, f"{side}_ramp", p0, p1, K.BASE_R, 0.02)
    _cyl(tray, f"{side}_drum", (bx, by, top), (bx, by, zt - 0.010), K.BASE_R, 0.07)
    cx, cy = ox + K.CAP_C[0], oy + out * K.CAP_C[1]
    nc = np.array([0.0, -out * np.sin(K.CAP_TILT), np.cos(K.CAP_TILT)])
    c0 = np.array([cx, cy, zc + np.tan(K.CAP_TILT) * K.CAP_C[1]]); c1 = c0 + K.CAP_T * nc
    _cyl(tray, f"{side}_cap", c0, c1, K.CAP_R, 0.01)


def build(out=os.path.join(B.ASSETS, "scene_carry.xml"), obj_pos=None, tray_pos=None, tray_yaw=None, offset=(0, 0)):
    tmp = out + ".base.xml"
    B.TRAY = dict(pos=C.TRAY_XY, yaw=C.TRAY_YAW, **C.TRAY)            # build_scene read task_config at import time
    B.OBJ.update(C.OBJECT)
    B.build(out=tmp, obj_pos=obj_pos, tray_pos=tray_pos, tray_yaw=tray_yaw)
    root = ET.parse(tmp).getroot(); os.remove(tmp)
    wb, asset, eq, act = root.find("worldbody"), root.find("asset"), root.find("equality"), root.find("actuator")

    root.find("option").set("noslip_iterations", os.environ.get("CHAIN_NOSLIP", "20"))

    desk = wb.find("geom[@name='desk']")
    pos = np.fromstring(desk.get("pos"), sep=" ")
    pos[:2] += offset
    desk.set("pos", " ".join(map(str, pos)))

    # ---- floating base held by a weld
    pelvis = next(b for b in wb.findall("body") if b.get("name") == "pelvis")
    fj = ET.Element("freejoint", name="floating_base_joint"); pelvis.insert(0, fj)
    ET.SubElement(wb, "body", name="base_anchor", mocap="true", pos=pelvis.get("pos"))
    ET.SubElement(eq, "weld", name="base_weld", body1="base_anchor", body2="pelvis", solref="0.004 1")

    # ---- hands: right re-mounted, left added
    for side in ("right", "left"):
        wrist = next(b for b in root.iter("body") if b.get("name") == f"{side}_wrist_yaw_link")
        # Replace the stock hand mass with the bare wrist and adapter, as in post_contact.
        wrist.find("inertial").set("mass", "0.1246")
        if side == "right":
            mount = next(b for b in wrist.findall("body") if b.get("name") == "right_revo2")
        else:
            for g in list(wrist.findall("geom")):
                if g.get("mesh") == "left_rubber_hand":
                    wrist.remove(g)
            meshes, hbody = B.revo2_body("left")
            for me in meshes:
                asset.append(me)
            mount = ET.SubElement(wrist, "body", name="left_revo2")
            mount.append(hbody)
            ET.SubElement(hbody, "site", name="left_palm", pos="0.014 0.0 0.065", size="0.006", rgba="0 1 0 1", group="3")
            for f in ("index", "middle", "ring", "pinky"):
                ET.SubElement(eq, "joint", joint1=f"left_{f}_distal_joint", joint2=f"left_{f}_proximal_joint",
                              polycoef="0 1.155 0 0 0", solref="0.005 1")
            ET.SubElement(eq, "joint", joint1="left_thumb_distal_joint", joint2="left_thumb_proximal_joint",
                          polycoef="0 1 0 0 0", solref="0.005 1")
            for a in B.HAND_ACT:
                ET.SubElement(act, "position", name=f"rv2l_{a}", joint=f"left_{a}_joint", kp="4", kv="0.06",
                              ctrlrange="0 1.57" if a == "thumb_metacarpal" else ("0 1.03" if "thumb" in a else "0 1.41"),
                              forcerange="-1.5 1.5")
        mount.set("pos", f"{K.HAND_X} 0 0"); mount.set("xyaxes", K.MOUNT_XYAXES[side])

    # ---- tray: flat plate + sloped rim + handles (the tag and the tray_center site stay)
    tray = next(b for b in wb.findall("body") if b.get("name") == "tray")
    hx, hy, hz = C.TRAY["half"]
    box = next(g for g in tray.findall("geom") if g.get("name") == "tray_geom")
    fx, fy = hx - K.RIM, hy - K.RIM
    box.set("size", f"{fx} {fy} {hz}"); box.set("mass", f"{K.TRAY_MASS * 0.7:.4f}"); box.set("rgba", "0.62 0.45 0.28 1")
    for k, v in CON.items():
        box.set(k, v)
    L = K.RIM * np.sqrt(2) / 2
    for i, (px, py, sx, sy, eul) in enumerate(((fx + K.RIM / 2, 0, K.RIM_T / 2, hy, f"0 {np.pi / 4} 0"),
                                               (-fx - K.RIM / 2, 0, K.RIM_T / 2, hy, f"0 {-np.pi / 4} 0"),
                                               (0, fy + K.RIM / 2, hx, K.RIM_T / 2, f"{-np.pi / 4} 0 0"),
                                               (0, -fy - K.RIM / 2, hx, K.RIM_T / 2, f"{np.pi / 4} 0 0"))):
        ET.SubElement(tray, "geom", name=f"rim{i}", type="box", pos=f"{px} {py} {hz + K.RIM / 2}", euler=eul,
                      size=f"{sx} {sy} {L}", mass=f"{K.TRAY_MASS * 0.075:.4f}", rgba="0.62 0.45 0.28 1", **CON)
    for side in ("left", "right"):
        handle(tray, side, hz)
    with open(out, "w") as f:
        f.write(ET.tostring(root, encoding="unicode"))
    return out


if __name__ == "__main__":
    import mujoco
    p = build()
    m = mujoco.MjModel.from_xml_path(p)
    print(p, "nq", m.nq, "nu", m.nu, "nbody", m.nbody, "tray mass", m.body_subtreemass[m.body("tray").id])
