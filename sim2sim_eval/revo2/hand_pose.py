"""Official BrainCo Revo2 (brainco-description/revo2_system) at a fixed finger posture.

hand_parts(side, q) -> (parts, inertial)
  parts:    [(mesh_path, pos, quat_wxyz)] of every link mesh, in the hand_base_link frame
  inertial: composite rigid-body mass / com / full inertia (about com) in the hand_base_link frame
Hand frame: +z = finger direction, +x = palm side (fingers curl toward +x), thumb on -y (left) / +y (right).
q: dict joint-suffix -> angle [rad], e.g. {"thumb_metacarpal": 0.3, "index_proximal": 0.1, ...};
   "proximal"/"distal" set all four fingers at once. Missing joints = 0 (open hand).
"""
import os, xml.etree.ElementTree as ET
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FINGERS = ("index", "middle", "ring", "pinky")


def _model(side):
    import mujoco
    r = ET.parse(os.path.join(HERE, f"revo2_{side}.urdf")).getroot()
    for l in r.findall("link"):
        for e in l.findall("collision"):
            l.remove(e)
    for j in r.findall("joint"):
        for e in j.findall("mimic"):
            j.remove(e)
    for mesh in r.iter("mesh"):
        mesh.set("filename", os.path.basename(mesh.get("filename")))
    mj = ET.SubElement(r, "mujoco")
    ET.SubElement(mj, "compiler", fusestatic="false", discardvisual="false", meshdir=os.path.join(HERE, "meshes", side))
    return mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))


def joint_values(side, q):
    out = {}
    for f in FINGERS:
        out[f"{side}_{f}_proximal_joint"] = q.get(f"{f}_proximal", q.get("proximal", 0.0))
        out[f"{side}_{f}_distal_joint"] = q.get(f"{f}_distal", q.get("distal", 0.0))
    for t in ("metacarpal", "proximal", "distal"):
        out[f"{side}_thumb_{t}_joint"] = q.get(f"thumb_{t}", 0.0)
    return out


def hand_parts(side, q):
    import mujoco
    from scipy.spatial.transform import Rotation as R
    m = _model(side); d = mujoco.MjData(m)
    jv = joint_values(side, q)
    for j in range(m.njnt):
        n = m.joint(j).name
        if n in jv:
            lo, hi = m.jnt_range[j]
            d.qpos[m.jnt_qposadr[j]] = float(np.clip(jv[n], lo, hi))
    mujoco.mj_forward(m, d)
    b = m.body(f"{side}_hand_base_link").id
    Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
    parts = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        # use the LINK frame (URDF visual origins are identity): MuJoCo re-centres every mesh at compile time,
        # so geom_xpos would double-count that offset when the mesh is loaded again in another model
        mesh = m.mesh(m.geom_dataid[g]).name
        k = m.geom_bodyid[g]
        Rg = Rb.T @ d.xmat[k].reshape(3, 3)
        x, y, z, w = R.from_matrix(Rg).as_quat()
        parts.append((mesh, (Rb.T @ (d.xpos[k] - pb)).tolist(), [w, x, y, z]))
    M, c = 0.0, np.zeros(3)
    for k in range(1, m.nbody):
        M += m.body_mass[k]; c += m.body_mass[k] * (Rb.T @ (d.xipos[k] - pb))
    c /= M
    I = np.zeros((3, 3))
    for k in range(1, m.nbody):
        mk = m.body_mass[k]
        if mk == 0:
            continue
        Ri = Rb.T @ d.ximat[k].reshape(3, 3)
        r_ = Rb.T @ (d.xipos[k] - pb) - c
        I += Ri @ np.diag(m.body_inertia[k]) @ Ri.T + mk * (r_ @ r_ * np.eye(3) - np.outer(r_, r_))
    return parts, {"mass": M, "com": c.tolist(), "inertia": I.tolist()}


def mesh_file(side, mesh_name):
    # MuJoCo names URDF meshes after the file stem
    p = os.path.join(HERE, "meshes", side, mesh_name + ".STL")
    assert os.path.exists(p), p
    return p
