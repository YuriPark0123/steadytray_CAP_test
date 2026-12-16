"""Composite rigid-body inertia of the official BrainCo Revo2 URDF at a given finger posture."""
import sys, json, xml.etree.ElementTree as ET
import numpy as np, mujoco
src, side, posture = sys.argv[1], sys.argv[2], sys.argv[3]
r = ET.parse(src).getroot()
for l in r.findall("link"):
    for tag in ("visual", "collision"):
        for e in l.findall(tag): l.remove(e)
mj = ET.SubElement(r, "mujoco"); ET.SubElement(mj, "compiler", fusestatic="false", discardvisual="true")
for j in r.findall("joint"):
    for e in j.findall("mimic"): j.remove(e)
m = mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))
d = mujoco.MjData(m)
grasp = {"thumb_metacarpal": 1.2, "thumb_proximal": 0.6, "thumb_distal": 0.6,
         "proximal": 1.2, "distal": 1.2}
for j in range(m.njnt):
    n = m.joint(j).name
    if posture == "grasp":
        if "thumb_metacarpal" in n: v = grasp["thumb_metacarpal"]
        elif "thumb_proximal" in n: v = grasp["thumb_proximal"]
        elif "thumb_distal" in n: v = grasp["thumb_distal"]
        elif "proximal" in n: v = grasp["proximal"]
        elif "distal" in n: v = grasp["distal"]
        else: v = 0
    else:
        v = 0
    d.qpos[m.jnt_qposadr[j]] = v
mujoco.mj_forward(m, d)
base = m.body(f"{side}_hand_base_link").id
# composite about COM, expressed in hand-base frame
Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
M = 0; c = np.zeros(3)
for b in range(1, m.nbody):
    M += m.body_mass[b]; c += m.body_mass[b] * (Rb.T @ (d.xipos[b] - pb))
c /= M
I = np.zeros((3, 3))
for b in range(1, m.nbody):
    mb = m.body_mass[b]
    if mb == 0: continue
    Ri = Rb.T @ d.ximat[b].reshape(3, 3)
    Ib = Ri @ np.diag(m.body_inertia[b]) @ Ri.T
    r_ = Rb.T @ (d.xipos[b] - pb) - c
    I += Ib + mb * (r_ @ r_ * np.eye(3) - np.outer(r_, r_))
tips = {m.body(b).name: (Rb.T @ (d.xpos[b] - pb)).round(3).tolist() for b in range(m.nbody) if m.body(b).name.endswith("tip_link")}
print(json.dumps({"mass": float(M), "com": c.tolist(), "inertia": I.tolist(), "tips": tips}))
