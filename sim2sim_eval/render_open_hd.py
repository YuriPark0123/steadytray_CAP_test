"""HD (1920x1080) multi-camera video of one tray-mount episode, for the human-like open-palm variants.
Usage: python -I render_open_hd.py VARIANT LEVEL EP OUT_PREFIX
Same seed/duration as eval_tray_mount.py, so the outcome matches episodes.jsonl."""
import sys, os, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_tray_mount as E

variant, level, ep, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
FIXTURE = "--fixture" in sys.argv  # draw (visual only) the pad + strap that would realise the soft fixation
x = E.build_xml(variant, None); tree = ET.parse(x); root = tree.getroot()
vis = root.find("visual") if root.find("visual") is not None else ET.SubElement(root, "visual")
gl = vis.find("global") if vis.find("global") is not None else ET.SubElement(vis, "global")
gl.set("offwidth", "1920"); gl.set("offheight", "1080")
q = vis.find("quality") if vis.find("quality") is not None else ET.SubElement(vis, "quality")
q.set("shadowsize", "8192"); q.set("offsamples", "8")
root.find(".//body[@name='plate']/geom").set("rgba", "1 0.15 0.1 0.3")  # see the palms through the tray
if FIXTURE:
    # wrist_yaw_link frame (= world axes at the default arm pose). Palm top is 20 mm above the wrist axis, the tray
    # bottom rests on the wrist housings at 30.5 mm. Tray is NOT drilled and nothing is on its top surface:
    #   green  = rubber pad on the palm (20-27 mm), dark = hook-and-loop (velcro) layer bonded to the tray bottom (27-30.5 mm)
    #   yellow = 2 elastic bands around the hand only (palm + back of hand), holding the pad on the palm
    for side, sg in (("left", 1), ("right", -1)):
        w = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        vis_ = dict(contype="0", conaffinity="0", density="0", group="0")
        ET.SubElement(w, "geom", type="box", pos=f"0.089 {-sg * 0.005} 0.0235", size="0.045 0.029 0.0035", rgba="0.1 0.85 0.3 1", **vis_)
        ET.SubElement(w, "geom", type="box", pos=f"0.089 {-sg * 0.005} 0.0288", size="0.045 0.029 0.0017", rgba="0.15 0.15 0.15 1", **vis_)
        for sx in (0.062, 0.118):
            band = "1 0.9 0.1 1"
            ET.SubElement(w, "geom", type="box", pos=f"{sx} 0 0.0212", size="0.0125 0.041 0.0012", rgba=band, **vis_)    # across palm (under pad)
            ET.SubElement(w, "geom", type="box", pos=f"{sx} 0 -0.0222", size="0.0125 0.041 0.0012", rgba=band, **vis_)   # back of hand
            for y in (0.040, -0.040):
                ET.SubElement(w, "geom", type="box", pos=f"{sx} {y} -0.0005", size="0.0125 0.0012 0.0217", rgba=band, **vis_)
xp = x.replace(".xml", "_hd.xml"); tree.write(xp)

desc = {"revo2_open": "both palms up, open hand, tray resting on palms/fingertips + G1 wrist housings",
        "revo2_open_up": "both palms up, open hand on a +21 mm adapter: tray on palms/fingers only",
        "revo2_open_clamp": "both palms up, open hand, tray held firmly (soft clamp, like a rubber grip)"}[variant]
cap = f"Revo2 hand = real link meshes WITH collision (fingers held at the pose)\n{desc}"
if FIXTURE:
    cap = ("Fixation (drawn only): GREEN = rubber pad on the palm, DARK = velcro to the tray underside (tray not drilled)\n"
           "YELLOW = elastic bands around the hand only, holding the pad on the palm (tray top stays free)\n"
           "Simulated as a soft spring tray<->hand (30 ms); pad/bands themselves have no physics")
hd = {"size": (1920, 1080), "title": f"{variant} | {level}, seed {ep}",
      "cams": [dict(name="1_wide", track="pelvis", offset=(0.2, 0, 0.2), distance=1.9, elevation=-18, azimuth=145, caption=cap),
               dict(name="2_front_below_both_hands", track="pelvis", offset=(0.3, 0, 0.12), distance=0.8, elevation=8, azimuth=180, caption=cap),
               dict(name="3_left_hand_side_below", track="left_wrist_yaw_link", offset=(0.1, 0.03, 0.03), distance=0.5, elevation=12, azimuth=-90, caption=cap),
               dict(name="4_top_through_tray", track="pelvis", offset=(0.3, 0, 0.12), distance=0.8, elevation=-55, azimuth=200, caption=cap)]}
if FIXTURE:
    hd["cams"] = [dict(name="fixture_close_left", track="left_wrist_yaw_link", offset=(0.09, -0.02, 0.02), distance=0.40, elevation=4, azimuth=215, caption=cap),
                  dict(name="fixture_wide", track="pelvis", offset=(0.3, 0, 0.12), distance=0.95, elevation=-30, azimuth=160, caption=cap)]
    if "--still" in sys.argv:
        import mujoco, numpy as np, imageio
        m = mujoco.MjModel.from_xml_path(xp); d = mujoco.MjData(m); mujoco.mj_forward(m, d); rr = mujoco.Renderer(m, 540, 960); ims = []
        for cs in hd["cams"]:
            c = mujoco.MjvCamera(); c.lookat[:] = d.xpos[m.body(cs["track"]).id] + np.array(cs["offset"])
            c.distance, c.elevation, c.azimuth = cs["distance"], cs["elevation"], cs["azimuth"]; rr.update_scene(d, c); ims.append(rr.render())
        imageio.imwrite(out + "_still.png", np.concatenate(ims, 1)); sys.exit()
r = E.episode((variant, level, ep, xp, 20.0, out + ".mp4", False, hd))
print(variant, level, ep, "success" if r["success"] else r["fail"])
