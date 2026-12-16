"""Stream AprilTag object observations over UDP (for when the camera is not on the policy PC).

The G1's built-in head D435i (the `d435_link` frame the policy was trained with) is wired to the
robot's on-board computer (PC2), not to an external host. In that case run the detector on PC2 and
send the result to the host PC that runs deploy_real.py:

  on PC2 (camera side):
      python deploy/scripts/tag_bridge.py serve --host_ip 192.168.123.99 --port 9870 \
          --config deploy/configs/g1_29dof_walk.yaml --object_obs_size 7
  on the host PC: deploy_real.py ... --tag_source udp --tag_port 9870

Ages are measured on the sending side (no clock sync needed); the receiver adds the time elapsed
since the packet arrived. `UdpTagSource` exposes the same interface as AprilTagDetector.
"""
import json
import socket
import threading
import time

import numpy as np


class UdpTagSource:
    def __init__(self, port: int = 9870, object_obs_size: int = 7, bind_ip: str = "0.0.0.0"):
        self.port, self.bind_ip = port, bind_ip
        self.object_obs_size = object_obs_size
        self.lock = threading.Lock()
        self.obs = np.zeros(object_obs_size)
        self.quat = np.zeros(4)
        self.detected = False
        self.age_at_send = float("inf")  # time since last detection, at sender
        self.recv_time = None
        self.latency = None
        self.running = False

    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.bind_ip, self.port))
        self.sock.settimeout(0.2)
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        print(f"UDP tag source listening on {self.bind_ip}:{self.port}")

    def _loop(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            msg = json.loads(data.decode())
            obs = np.asarray(msg["obs"], dtype=np.float64)
            if obs.size != self.object_obs_size:
                print(f"UDP tag source: size mismatch {obs.size} != {self.object_obs_size}; "
                      f"start the bridge with --object_obs_size {self.object_obs_size}")
                continue
            with self.lock:
                self.obs, self.quat = obs, np.asarray(msg["quat"])
                self.detected = bool(msg["detected"])
                self.age_at_send = float(msg["age"])
                self.latency = msg.get("latency")
                self.recv_time = time.time()

    def stop(self):
        self.running = False
        if getattr(self, "thread", None):
            self.thread.join(timeout=1.0)
        self.sock.close()

    def _stale(self):
        return self.recv_time is None or time.time() - self.recv_time > 0.2  # bridge dead

    def get_object_obs(self):
        with self.lock:
            return self.obs.copy()

    def get_last_quat(self):
        with self.lock:
            return self.quat.copy()

    def is_target_detected(self):
        with self.lock:
            return self.detected and not self._stale()

    def get_time_since_last_detection(self):
        with self.lock:
            if self.recv_time is None:
                return float("inf")
            return self.age_at_send + (time.time() - self.recv_time)

    def get_latency_stats(self):
        with self.lock:
            return self.latency


def serve(args):
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from scripts.apriltag_camera import AprilTagDetector
    from scripts.config import Config

    det = AprilTagDetector(object_obs_size=args.object_obs_size, **Config(args.config).camera)
    det.start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    period = 1.0 / args.rate
    print(f"Streaming tag obs to {args.host_ip}:{args.port} at {args.rate} Hz (Ctrl+C to stop)")
    n = 0
    try:
        while True:
            t0 = time.time()
            msg = {"obs": det.get_object_obs().tolist(), "quat": det.get_last_quat().tolist(),
                   "detected": det.is_target_detected(), "age": det.get_time_since_last_detection(),
                   "latency": det.get_latency_stats()}
            if msg["age"] == float("inf"):
                msg["age"] = 1e9
            sock.sendto(json.dumps(msg).encode(), (args.host_ip, args.port))
            n += 1
            if n % (int(args.rate) * 2) == 0:
                print(f"detected={msg['detected']} latency={msg['latency']}")
            time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        det.stop()


def listen(args):
    src = UdpTagSource(args.port, args.object_obs_size)
    src.start()
    try:
        while True:
            time.sleep(0.5)
            print(f"detected={src.is_target_detected()} since_det={src.get_time_since_last_detection():.3f}s "
                  f"obs={np.round(src.get_object_obs(), 3)} latency={src.get_latency_stats()}")
    except KeyboardInterrupt:
        src.stop()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("serve", help="run on the PC that has the camera")
    s.add_argument("--host_ip", required=True, help="IP of the PC running deploy_real.py")
    s.add_argument("--port", type=int, default=9870)
    s.add_argument("--rate", type=float, default=100.0)
    s.add_argument("--config", default="deploy/configs/g1_29dof_walk.yaml")
    s.add_argument("--object_obs_size", type=int, default=7, help="7 for the released policy (pos + quat)")
    l = sub.add_parser("listen", help="debug receiver on the host PC")
    l.add_argument("--port", type=int, default=9870)
    l.add_argument("--object_obs_size", type=int, default=7)
    a = ap.parse_args()
    serve(a) if a.mode == "serve" else listen(a)
