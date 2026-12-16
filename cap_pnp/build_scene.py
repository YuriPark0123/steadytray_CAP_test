"""Build the MuJoCo scene for the Code-as-Policy pick-and-place task.

G1 29-DoF (pelvis fixed: the robot starts standing in front of the desk, balance is assumed to be handled by
the locomotion controller) + articulated BrainCo Revo2 right hand (official URDF, 6 actuated DoF, mimic joints as
equality constraints) + desk + tray (AprilTag tag16h5 ID1) + object (tag16h5 ID0 on its top face) +
head D435 camera at the `d435_camera_frame` pose used by SteadyTray.

    python cap_pnp/build_scene.py            # writes cap_pnp/assets/scene.xml
"""
import os, sys, tempfile, xml.etree.ElementTree as ET
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
G1_XML = os.path.join(ROOT, "deploy/deploy_mujoco/g1_xml/g1_29dof.xml")
G1_MESH = os.path.join(ROOT, "deploy/deploy_mujoco/g1_xml/meshes")
REVO2 = os.path.join(ROOT, "sim2sim_eval/revo2")
ASSETS = os.path.join(HERE, "assets")

# ---------------------------------------------------------------- task layout: see task_config.py
sys.path.insert(0, HERE)
import task_config as C
DESK = C.DESK
TRAY = dict(pos=C.TRAY_XY, yaw=C.TRAY_YAW, **C.TRAY)
OBJ = dict(pos=C.OBJECT_XY, **C.OBJECT)
TAG_OBJ = dict(id=C.TAG_OBJECT_ID, size=C.TAG_SIZES[C.TAG_OBJECT_ID])
TAG_TRAY = dict(id=C.TAG_TRAY_ID, size=C.TAG_SIZES[C.TAG_TRAY_ID])
TRAY_TAG_OFFSET = C.TRAY_TAG_OFFSET
STAND = C.STAND
HAND_ACT = ["thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"]


def tag_png(tag_id, path, px_per_cell=32):
    """tag16h5 image incl. a 1-cell white quiet zone: 8x8 cells, black square = inner 6x6."""
    D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
    bits = cv2.aruco.generateImageMarker(D, tag_id, 6, borderBits=1)
    img = cv2.resize(bits, (6 * px_per_cell,) * 2, interpolation=cv2.INTER_NEAREST)
    img = cv2.copyMakeBorder(img, *(px_per_cell,) * 4, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))


def tag_mesh(asset, name, black_size, thick=0.0006):
    """Thin box mesh whose top face carries the whole texture (incl. white border). Top face at z=0."""
    s = black_size * 8 / 6 / 2
    v = [(-s, -s, -thick), (s, -s, -thick), (s, s, -thick), (-s, s, -thick), (-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)]
    # texture oriented so the printed image top points along mesh +y (verified with apriltag in perc_test)
    tc = [(1, 0), (0, 0), (0, 1), (1, 1)] * 2
    f = [(4, 5, 6), (4, 6, 7), (0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    ET.SubElement(asset, "mesh", name=name, vertex=" ".join(f"{a:.5f}" for p in v for a in p),
                  texcoord=" ".join(f"{a}" for p in tc for a in p), face=" ".join(str(i) for t in f for i in t))


def revo2_body(side="right"):
    """Compile the official URDF with MuJoCo and return (asset mesh elements, root <body> element)."""
    r = ET.parse(os.path.join(REVO2, f"revo2_{side}.urdf")).getroot()
    for l in r.findall("link"):
        for e in l.findall("collision"):
            l.remove(e)
    for j in r.findall("joint"):
        for e in j.findall("mimic"):
            j.remove(e)
    for mesh in r.iter("mesh"):
        mesh.set("filename", os.path.basename(mesh.get("filename")))
    mj = ET.SubElement(r, "mujoco")
    ET.SubElement(mj, "compiler", fusestatic="false", discardvisual="false", strippath="true",
                  meshdir=os.path.join(REVO2, "meshes", side))
    m = mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "h.xml"); mujoco.mj_saveLastXML(p, m)
        x = ET.parse(p).getroot()
    meshes = []
    for me in x.find("asset").findall("mesh"):
        me.set("file", os.path.join(REVO2, "meshes", side, os.path.basename(me.get("file"))))
        me.set("name", "rv2_" + me.get("name")); meshes.append(me)
    body = x.find("worldbody").find("body")
    # a *_visual_link mesh is only a duplicate if its body also has a non-visual mesh (base link); the thumb proximal
    # phalanx has ONLY a visual mesh and must collide, otherwise the thumb passes through the object
    dup_visual = set()
    for b in body.iter("body"):
        ms = [g.get("mesh") for g in b.findall("geom")]
        if any("visual" in m for m in ms) and any("visual" not in m for m in ms):
            dup_visual |= {m for m in ms if "visual" in m}
    if any("visual" in m for m in [g.get("mesh") for g in body.findall("geom")]) and \
            any("visual" not in m for m in [g.get("mesh") for g in body.findall("geom")]):
        dup_visual |= {g.get("mesh") for g in body.findall("geom") if "visual" in g.get("mesh")}
    for g in body.iter("geom"):
        is_dup = g.get("mesh") in dup_visual
        g.set("mesh", "rv2_" + g.get("mesh"))
        for k in ("contype", "conaffinity", "group", "density"):
            g.attrib.pop(k, None)
        if is_dup:
            g.set("contype", "0"); g.set("conaffinity", "0"); g.set("group", "1")
        else:
            g.set("contype", "2"); g.set("conaffinity", "1"); g.set("condim", "4")
            g.set("friction", "1.2 0.02 0.001"); g.set("solref", "0.004 1"); g.set("solimp", "0.95 0.99 0.001")
        g.set("rgba", "0.12 0.12 0.14 1")
    for j in body.iter("joint"):
        j.set("damping", "0.02"); j.set("armature", "0.0005")
    return meshes, body


def build(out=os.path.join(ASSETS, "scene.xml"), obj_pos=None, tray_pos=None, tray_yaw=None, obj_yaw=0.0):
    os.makedirs(ASSETS, exist_ok=True)
    for tid, fn in ((TAG_OBJ["id"], "tag_obj.png"), (TAG_TRAY["id"], "tag_tray.png")):
        if not os.path.exists(os.path.join(ASSETS, fn)):          # parallel workers: write once, atomically
            tmp = os.path.join(ASSETS, f".{fn}.{os.getpid()}.png"); tag_png(tid, tmp); os.replace(tmp, os.path.join(ASSETS, fn))
    obj_xy = obj_pos if obj_pos is not None else OBJ["pos"]
    tray_xy = tray_pos if tray_pos is not None else TRAY["pos"]
    tyaw = TRAY["yaw"] if tray_yaw is None else tray_yaw

    root = ET.parse(G1_XML).getroot()
    root.set("model", "g1_revo2_cap_pnp")
    root.find("compiler").set("meshdir", G1_MESH)
    opt = ET.Element("option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="10")
    root.insert(1, opt)
    asset = root.find("asset")

    # ---- robot geoms: collide with the world, never with each other (contype 2 / conaffinity 1)
    for g in root.find("worldbody").iter("geom"):
        if g.get("contype") != "0":
            g.set("contype", "2"); g.set("conaffinity", "1")

    # ---- fixed base: drop the free joint (pelvis height set below so the soles touch the floor)
    pelvis = root.find("worldbody").find("body")
    pelvis.remove(pelvis.find("joint"))

    # ---- head camera at d435_camera_frame (torso_link frame); site x = optical axis, pitched down 47.6 deg
    torso = next(b for b in root.iter("body") if b.get("name") == "torso_link")
    Rs = R.from_euler("xyz", [0, 0.8307767239493009, 0]).as_matrix()
    fwd, left, up = Rs[:, 0], Rs[:, 1], Rs[:, 2]
    cam_x, cam_y = -left, up      # MuJoCo camera looks along -z: z = -fwd
    ET.SubElement(torso, "camera", name="head_d435", pos="0.0576235 0.01753 0.42987", fovy="42",
                  xyaxes=" ".join(f"{v:.6f}" for v in np.r_[cam_x, cam_y]))
    ET.SubElement(torso, "site", name="d435_camera_frame", pos="0.0576235 0.01753 0.42987",
                  euler="0 0.8307767239493009 0", size="0.01", rgba="1 0 0 0.5", group="3")

    # ---- right hand: replace rubber hand by the articulated Revo2
    wrist = next(b for b in root.iter("body") if b.get("name") == "right_wrist_yaw_link")
    for g in list(wrist.findall("geom")):
        if g.get("mesh") == "right_rubber_hand":
            wrist.remove(g)
    meshes, hbody = revo2_body("right")
    for me in meshes:
        asset.append(me)
    mount = ET.SubElement(wrist, "body", name="right_revo2", pos="0.0415 0 0", xyaxes="0 0 1 0 -1 0")
    mount.append(hbody)
    # palm frame for the controller: on the palm surface, x = palm normal, z = finger direction
    ET.SubElement(hbody, "site", name="right_palm", pos="0.014 0.0 0.065", size="0.006", rgba="0 1 0 1", group="3")

    # ---- equality constraints for the coupled finger joints, hand actuators
    eq = ET.SubElement(root, "equality")
    for f in ("index", "middle", "ring", "pinky"):
        ET.SubElement(eq, "joint", joint1=f"right_{f}_distal_joint", joint2=f"right_{f}_proximal_joint",
                      polycoef="0 1.155 0 0 0", solref="0.005 1")
    ET.SubElement(eq, "joint", joint1="right_thumb_distal_joint", joint2="right_thumb_proximal_joint",
                  polycoef="0 1 0 0 0", solref="0.005 1")
    act = root.find("actuator")
    for a in HAND_ACT:
        j = f"right_{a}_joint"
        ET.SubElement(act, "position", name=f"rv2_{a}", joint=j, kp="4", kv="0.06",
                      ctrlrange="0 1.57" if a == "thumb_metacarpal" else ("0 1.03" if "thumb" in a else "0 1.41"),
                      forcerange="-1.5 1.5")

    # ---- world: lights, floor, desk, tray, object, tags
    tex_o = ET.SubElement(asset, "texture", name="tag_obj", type="2d", file=os.path.join(ASSETS, "tag_obj.png"))
    tex_t = ET.SubElement(asset, "texture", name="tag_tray", type="2d", file=os.path.join(ASSETS, "tag_tray.png"))
    ET.SubElement(asset, "material", name="tag_obj", texture="tag_obj", specular="0", shininess="0")
    ET.SubElement(asset, "material", name="tag_tray", texture="tag_tray", specular="0", shininess="0")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3",
                  width="300", height="300", mark="edge", markrgb="0.8 0.8 0.8")
    ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="5 5", texuniform="true", reflectance="0.1")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.3 0.5 0.7", rgb2="0 0 0",
                  width="512", height="3072")
    tag_mesh(asset, "tagmesh_obj", TAG_OBJ["size"]); tag_mesh(asset, "tagmesh_tray", TAG_TRAY["size"])

    wb = root.find("worldbody")
    ET.SubElement(wb, "light", pos="0.5 0 2.2", dir="0 0 -1", directional="true", diffuse="0.6 0.6 0.6")
    ET.SubElement(wb, "light", pos="-0.5 0.5 2.0", dir="0.5 -0.3 -1", diffuse="0.4 0.4 0.4")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="0 0 0.05", material="grid", contype="1", conaffinity="3")
    dx, dh = (DESK["x1"] - DESK["x0"]) / 2, DESK["h"] / 2
    ET.SubElement(wb, "geom", name="desk", type="box", pos=f"{DESK['x0'] + dx} 0 {dh}", size=f"{dx} {DESK['y']} {dh}",
                  rgba="0.55 0.42 0.3 1", contype="1", conaffinity="3", friction="0.8 0.005 0.0001")
    th = TRAY["half"]
    tray = ET.SubElement(wb, "body", name="tray", pos=f"{tray_xy[0]} {tray_xy[1]} {DESK['h'] + th[2] + 0.0005}",
                         euler=f"0 0 {tyaw}")
    ET.SubElement(tray, "freejoint", name="tray_free")
    ET.SubElement(tray, "geom", name="tray_geom", type="box", size=" ".join(map(str, th)), mass=str(TRAY["mass"]),
                  rgba="0.85 0.2 0.2 1", contype="1", conaffinity="3", friction="0.8 0.005 0.0001")
    ET.SubElement(tray, "geom", name="tray_tag", type="mesh", mesh="tagmesh_tray", material="tag_tray",
                  pos=f"{TRAY_TAG_OFFSET[0]} {TRAY_TAG_OFFSET[1]} {th[2] + 0.0006}", euler=f"0 0 {C.TRAY_TAG_UP_YAW - np.pi / 2}", contype="0", conaffinity="0", density="0")
    ET.SubElement(tray, "site", name="tray_center", pos=f"0 0 {th[2]}", size="0.005", group="3")
    obj = ET.SubElement(wb, "body", name="object", pos=f"{obj_xy[0]} {obj_xy[1]} {DESK['h'] + OBJ['half_h'] + 0.0005}",
                        euler=f"0 0 {obj_yaw}")
    ET.SubElement(obj, "freejoint", name="object_free")
    ET.SubElement(obj, "geom", name="object_geom", type="cylinder", size=f"{OBJ['radius']} {OBJ['half_h']}",
                  mass=str(OBJ["mass"]), rgba="0.95 0.75 0.2 1", contype="1", conaffinity="3", condim="4",
                  friction="1.0 0.02 0.001", solref="0.004 1", solimp="0.95 0.99 0.001")
    ET.SubElement(obj, "geom", name="object_tag", type="mesh", mesh="tagmesh_obj", material="tag_obj",
                  pos=f"0 0 {OBJ['half_h'] + 0.0006}", contype="0", conaffinity="0", density="0")

    # visual defaults
    vis = ET.Element("visual")
    ET.SubElement(vis, "headlight", diffuse="0.5 0.5 0.5", ambient="0.35 0.35 0.35", specular="0 0 0")
    ET.SubElement(vis, "global", offwidth="720", offheight="540", azimuth="-150", elevation="-25")
    ET.SubElement(vis, "quality", shadowsize="2048")
    root.insert(2, vis)

    # ---- standing height: put the soles on the floor with the STAND leg posture
    xml = ET.tostring(root, encoding="unicode")
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    for jn, v in STAND.items():
        d.qpos[m.jnt_qposadr[m.joint(jn).id]] = v
    mujoco.mj_forward(m, d)
    foot = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link")
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    zmin = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in foot)
    z0 = float(pelvis.get("pos").split()[2]) - zmin
    pelvis.set("pos", f"0 0 {z0:.4f}")
    xml = ET.tostring(root, encoding="unicode")
    with open(out, "w") as f:
        f.write(xml)
    return out


if __name__ == "__main__":
    p = build()
    m = mujoco.MjModel.from_xml_path(p)
    print(p, "nq", m.nq, "nu", m.nu, "nbody", m.nbody)
