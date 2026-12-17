"""Astra visual check of the side grasp on the real robot (local, hardware trials).

The arm stops a few centimetres in front of the can. The head-camera image (annotated with the planned palm
target, the model's palm point and its axes) and the numbers go to the signed-in Astra model through the Codex
App Server v2. Astra answers with a structured decision: proceed, adjust the grasp target by a bounded
offset in the robot frame, or abort. Astra never commands joints; the local code applies and limits the offset.
"""
import json
import os
import queue
import subprocess
import tempfile
import threading
import time

import numpy as np

from astra_llm import DEFAULT_ASTRA

MAX_STEP_MM = 40.0
SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["proceed", "adjust", "look", "abort"]},
        "dx_mm": {"type": "number"},
        "dy_mm": {"type": "number"},
        "dz_mm": {"type": "number"},
        "look_yaw_deg": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["decision", "dx_mm", "dy_mm", "dz_mm", "look_yaw_deg", "reason"],
    "additionalProperties": False,
}

PROMPT = """You are checking a real Unitree G1 robot grasp from its head camera, before contact.
Task: the RIGHT BrainCo Revo2 hand must grasp an upright cylinder (AprilTag id 0 on its lid) from the side with a
power grasp: palm flat against the cylinder's side, fingers horizontal wrapping around it, thumb up. The wrist and
the forearm must NOT touch the cylinder. Do not grasp from the top.

Robot frame (metres / millimetres): x forward, y left, z up, origin under the pelvis.
Image annotation (drawn from the robot's kinematic MODEL, which may be wrong by several cm):
- red circle "target": where the MODEL palm centre will be pushed at the final grasp
- green circle "palm(model)": where the MODEL thinks the palm centre is now
- magenta arrow: MODEL palm normal (direction the palm faces, should point at the cylinder)
- cyan arrow: MODEL finger direction
- blue dot: detected cylinder centre (from the tag and depth)
The waist has already been turned so that the cylinder and the hand are both near the image centre. You are
called repeatedly: after each of your moves a new picture is taken and you decide again (closed loop), so prefer
several moderate corrections over one large one.
Calibration note: earlier attempts showed the real palm ~7 cm further along the finger direction than the model
palm point; the model palm point has now been moved 6 cm along the fingers to compensate, so the green marker
should lie on the black palm. The annotations can still be off by a few cm (camera tilt), so judge from the REAL
hand in the image (black Revo2 hand, silver wrist) relative to the cylinder, not only from the markers.
If the fingers reach well past the cylinder (hand too far forward), move the target BACK along minus the finger
direction.

Current numbers:
{numbers}

Decide how the final grasp target should change so that the REAL palm centre ends against the cylinder side at
roughly the cylinder's mid height with fingers able to wrap it, and the wrist stays clear.
- "proceed": the hand is aligned; continue to the grasp unchanged (dx=dy=dz=0).
- "adjust": shift the grasp target by (dx_mm, dy_mm, dz_mm) in the robot frame, each within +-{max_mm:.0f} mm.
  Moving along MINUS the palm normal moves the hand away from the cylinder (use this if the wrist would hit it);
  moving along the finger direction slides the palm along the cylinder side.
- "look": the hand or the cylinder is not visible enough to judge. Set look_yaw_deg (-20..20; positive turns the
  camera to the LEFT, negative to the RIGHT) and the robot turns its waist (the hand stays still) and asks again.
- "abort": ONLY if unsafe (cylinder knocked over, hand pressing on something, wrong hand orientation). The hand then
  backs off and the robot re-detects and tries again.
If the hand is cut at the image edge but the parts you need (palm side facing the cylinder, wrist gap) are visible,
judge from what you see rather than asking to look again. The waist turns at most about +-28 deg.
Unused fields: 0. Give a short reason that states what you see in the image."""


def _ask(prompt, images, model=DEFAULT_ASTRA, timeout=180):
    args = [os.environ.get("CAP_CODEX_BIN", "codex"), "app-server", "--listen", "stdio://",
            "-c", 'web_search="disabled"']
    for feature in ("shell_tool", "unified_exec", "apps", "computer_use", "multi_agent", "hooks"):
        args.extend(["--disable", feature])
    env = {k: v for k, v in os.environ.items() if k not in ("CODEX_API_KEY", "OPENAI_API_KEY")}
    with tempfile.TemporaryDirectory(prefix="cap-vision-") as tmp:
        proc = subprocess.Popen(args, cwd=tmp, env=env, text=True, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        lines = queue.Queue(); deadline = time.monotonic() + timeout

        def read():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        def receive():
            try:
                line = lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise RuntimeError("Astra vision check timed out") from exc
            if line is None:
                raise RuntimeError("Codex App Server exited")
            return json.loads(line)

        def send(msg):
            print(json.dumps(msg), file=proc.stdin, flush=True)

        def request(number, method, **params):
            send(dict(id=number, method=method, params=params))
            while True:
                msg = receive()
                if "method" in msg and "id" in msg:
                    raise RuntimeError("Unexpected Codex tool or approval request")
                if msg.get("id") == number:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']['message']}")
                    return msg["result"]

        threading.Thread(target=read, daemon=True).start()
        try:
            request(1, "initialize", clientInfo=dict(name="steadytray-vision", version="1.0"))
            send(dict(method="initialized", params={}))
            account = request(2, "account/read", refreshToken=False)["account"]
            if not account or account["type"] != "chatgpt":
                raise RuntimeError("Sign in with ChatGPT using codex login first")
            thread = request(3, "thread/start", model=model, ephemeral=True, cwd=tmp, sandbox="read-only",
                             approvalPolicy="never",
                             developerInstructions="Answer only with the requested JSON. Never use tools or inspect files.")
            if thread["model"] != model:
                raise RuntimeError(f"Codex selected an unexpected model: {thread['model']}")
            tid = thread["thread"]["id"]
            inputs = [dict(type="text", text=prompt)] + [dict(type="localImage", path=p) for p in images]
            turn = request(4, "turn/start", threadId=tid, outputSchema=SCHEMA, input=inputs)
            answer = None
            while True:
                event = receive()
                method, data = event.get("method"), event.get("params", {})
                if method and "id" in event:
                    raise RuntimeError("Unexpected Codex tool or approval request")
                if data.get("threadId") != tid:
                    continue
                if method == "item/completed" and data.get("turnId") == turn["turn"]["id"]:
                    if data["item"]["type"] == "agentMessage":
                        answer = data["item"]["text"]
                if method == "turn/completed" and data["turn"]["id"] == turn["turn"]["id"]:
                    if data["turn"]["status"] != "completed" or not answer:
                        raise RuntimeError((data["turn"].get("error") or {}).get("message") or "no answer")
                    return json.loads(answer)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()


def annotate(frame, can_pos, target, palm, Rm, path):
    import cv2
    img = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)

    def px(p):
        pc = frame.cam_R.T @ (np.asarray(p, float) - frame.cam_pos)
        if pc[2] > -1e-3:
            return None
        return int(frame.K[0, 0] * pc[0] / -pc[2] + frame.K[0, 2]), int(-frame.K[1, 1] * pc[1] / -pc[2] + frame.K[1, 2])
    for p, col, lab in ((target, (0, 0, 255), "target"), (palm, (0, 255, 0), "palm(model)")):
        u = px(p)
        if u:
            cv2.circle(img, u, 8, col, 2); cv2.putText(img, lab, (u[0] + 10, u[1]), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 2)
    u = px(can_pos)
    if u:
        cv2.circle(img, u, 5, (255, 0, 0), -1)
    for k, col in ((0, (255, 0, 255)), (2, (255, 255, 0))):
        a, b = px(palm), px(np.asarray(palm) + Rm[:, k] * 0.06)
        if a and b:
            cv2.arrowedLine(img, a, b, col, 2)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    return path


PRECLOSE_PROMPT = """You are checking a real Unitree G1 robot grasp from its head camera, just BEFORE the fingers close.
Task: the RIGHT BrainCo Revo2 hand (black, silver wrist) is open beside an upright cylinder (a yellow jar with a blue
lid; a paper with AprilTag id 0 lies on the lid and overhangs its edge). Its four fingers are stacked vertically
(thumb side up), so the fingers will close around the cylinder at the height where they are now.
Previous attempt: the fingers closed too HIGH and grabbed the tag paper on the lid. The fingers must close around
the yellow body BELOW the lid, roughly at mid height, never on the lid or the paper.

Robot frame: x forward, y left, z up. Image annotation is from the robot MODEL (may be wrong by several cm):
red circle = commanded palm target, green = model palm, magenta = model palm normal, cyan = model finger direction,
blue dot = detected cylinder centre (mid height).

Current numbers:
{numbers}

Look at the REAL fingers relative to the lid and the yellow body.
- "proceed": the top (index) finger is clearly below the lid and the hand surrounds the body; close now.
- "adjust": move the hand by (dx_mm, dy_mm, dz_mm) before closing. Usually dz < 0 (down) if the fingers are at the
  lid/paper. Limits: dz in [-{max_mm:.0f}, +10] mm, dx and dy within +-15 mm. Do not move the hand into the desk.
- "look": the fingers are not visible enough; set look_yaw_deg (-20..20, positive = camera turns LEFT).
- "abort": ONLY if unsafe (cylinder knocked over, hand pressing on it). The hand then backs off and retries.
You are called repeatedly after each move (closed loop). Unused fields: 0.
Give a short reason that states where the top finger is relative to the lid."""


def aim(api, can):
    """Turn the waist (hand held still) so the midpoint of the cylinder and the hand is centred horizontally."""
    r = api.robot
    j = r.names.index("waist_yaw_joint")
    for _ in range(2):
        f = r.camera_frame(); f = r.camera_frame()
        palm, Rm = r.palm_pose()
        c = (np.asarray(can["pos"]) + palm + Rm[:, 2] * 0.05) / 2       # real palm is ~5 cm along the fingers
        pc = f.cam_R.T @ (c - f.cam_pos)
        if pc[2] > -1e-3:
            return
        err = f.K[0, 0] * pc[0] / -pc[2]                                  # px right of the image centre
        if abs(err) < 50:
            return
        target = r.q_des[j] - np.arctan2(err, f.K[0, 0])
        if abs(target - r.q_des[j]) < np.radians(1.5):
            return
        yaw = r.gaze_keep_palm(target)
        api._log("aim", None, dict(err_px=round(float(err)), waist_yaw_deg=round(float(np.degrees(yaw)), 1)))


def look(api, yaw_deg):
    r = api.robot
    j = r.names.index("waist_yaw_joint")
    if abs(abs(r.q_des[j]) - 0.5) < 0.01 and np.sign(yaw_deg) == np.sign(r.q_des[j]):
        api._log("look", round(float(yaw_deg), 1), "waist yaw at its limit")
        return
    yaw = r.gaze_keep_palm(r.q_des[j] + np.radians(np.clip(yaw_deg, -20, 20)))
    api._log("look", round(float(yaw_deg), 1), dict(waist_yaw_deg=round(float(np.degrees(yaw)), 1)))


def review(api, plan, can, round_no, out_dir, stage="near"):
    """One Astra look. Returns (decision, offset_m, reply). stage = near (before contact) or preclose."""
    r = api.robot
    f = r.camera_frame(); f = r.camera_frame()
    palm, Rm = r.palm_pose()
    tag = "astra" if stage == "near" else "preclose"
    path = annotate(f, can["pos"], plan.grasp.pos, palm, Rm, os.path.join(out_dir, f"{tag}_{round_no:02d}.jpg"))
    numbers = json.dumps(dict(
        cylinder_centre_m=np.round(can["pos"], 3).tolist(), cylinder_radius_mm=round(1000 * float(can.get("radius", 0)), 1),
        cylinder_height_mm=round(1000 * float(can.get("height", 0)), 1),
        grasp_target_m=np.round(plan.grasp.pos, 3).tolist(), model_palm_now_m=np.round(palm, 3).tolist(),
        model_palm_normal=np.round(Rm[:, 0], 3).tolist(), model_finger_dir=np.round(Rm[:, 2], 3).tolist(),
        model_thumb_dir=np.round(Rm[:, 1], 3).tolist(), check_round=round_no), indent=1)
    if stage == "near":
        reply = _ask(PROMPT.format(numbers=numbers, max_mm=MAX_STEP_MM), [path])
        lo, hi = [-MAX_STEP_MM] * 3, [MAX_STEP_MM] * 3
    else:
        reply = _ask(PRECLOSE_PROMPT.format(numbers=numbers, max_mm=MAX_STEP_MM), [path])
        lo, hi = [-15, -15, -MAX_STEP_MM], [15, 15, 10]
    d = np.clip([reply.get("dx_mm", 0), reply.get("dy_mm", 0), reply.get("dz_mm", 0)], lo, hi) / 1000.0
    if reply.get("decision") != "adjust":
        d = np.zeros(3)
    api._log("astra_review", f"{stage}{round_no}", dict(decision=reply.get("decision"), offset_mm=np.round(d * 1000, 1).tolist(),
                                           reason=reply.get("reason"), image=path))
    if reply.get("decision") == "look":
        api._log("astra_look", f"{stage}{round_no}", reply.get("look_yaw_deg"))
    print(f"[astra] {stage} round {round_no}: {reply.get('decision')} look={reply.get('look_yaw_deg')} offset_mm={np.round(d * 1000, 1).tolist()} "
          f"reason={reply.get('reason')}", flush=True)
    return reply.get("decision"), d, reply
