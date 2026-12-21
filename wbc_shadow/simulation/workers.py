"""Independent CPU workers. One request outstanding per producer, no backlog."""
import os
import select
import time
import numpy as np
from scipy.spatial.transform import Rotation
from common import Receiver, Gravity, state, ease
from trials import previous
from controller import WholeBodyQP

clock = time.monotonic_ns


def serve(sock, cpu, build, *args):
    os.sched_setaffinity(0, {cpu})
    step = build(*args)
    sock.send(b'ready')
    # The pipe is byte-oriented. A final request and the stop byte may
    # already be queued together, so never consume the next frame.
    size={policy:104,wrist:83,vision:26}[build]*8
    while True:
        buf = sock.recv(size)
        if buf == b'!':
            return
        if len(buf)!=size: raise RuntimeError("bad worker frame length")
        t = clock()
        msg = np.frombuffer(buf, dtype=np.float64)
        result = step(int(msg[0]), msg[2:])
        reply = np.empty(len(result)+4)
        reply[:2] = msg[:2]
        reply[2] = t
        reply[4:] = result
        reply[3] = clock()
        sock.send(reply.tobytes())


def policy(delay_tick,delay_ms=30):
    p, G = Receiver(), Gravity()
    def infer(k, x):
        vx = x[0]
        q, v, quat, gyro, prior, obj = np.split(x[1:], [29,58,62,65,94])
        g = G(q)
        action, goal = p.step_raw(q,v,quat,gyro,previous(p,q,v,prior,g),obj,vx)
        if not np.isfinite(action).all():
            raise ValueError('non-finite action')
        delta = p.kp*(goal-q)-p.kd*v+g-prior
        required = q+(prior+p.kd*v-g)/p.kp
        supported = np.all((required>=p.lo)&(required<=p.hi)) and max(abs(v))<=.15
        if k == delay_tick:
            time.sleep(delay_ms*.001)
        return np.concatenate((goal,g,[max(abs(delta[[1,7]])),float(supported),
            max(abs(v)), min(np.minimum(required-p.lo,p.hi-required))]))
    warm = np.zeros(102)
    warm[59] = warm[-4] = 1.
    for _ in range(16):
        infer(-2,warm)
    p.reset()
    return infer


def wrist(r, height, estimate=False):
    import mujoco as mj
    ctl = WholeBodyQP(r, height=height)
    def solve(k,x):
        r.d.qpos[:] = x[:72]
        if estimate and k==0:
            # Initial wrists must use the same local odometry frame as the IK input.
            mj.mj_kinematics(r.m,r.d)
            ctl.wrist={side:(r.d.xpos[a['body']].copy(),r.d.xmat[a['body']].reshape(3,3).copy())
                       for side,a in r.arms.items()}
            center=np.mean([p for p,R in ctl.wrist.values()],axis=0)
            ctl.origin=center+x[72:].reshape(3,3)@np.array([.196,0.,-.087])
        axis = x[74::3]
        rot = Rotation.from_rotvec(np.clip(.5*np.cross(axis,[0,0,1.]),-.06,.06)).as_matrix()
        z = height*ease((k*.002-.15)/1.6)
        targets = {s:(ctl.origin+rot@(p-ctl.origin)+[0.,0.,z]-r.origin_xy(),rot@R)
                   for s,(p,R) in ctl.wrist.items()}
        q, err = r.wrist_ik(targets, q0=state(r)[0], iters=12)
        if not np.isfinite(err) or err>.012:
            raise ValueError('wrist IK')
        return q[15:]+ctl.bias[15:]
    solve(0,np.r_[r.d.qpos,r.d.xmat[r.tray_b]])
    return solve


def vision(rec, frames, freeze_tick):
    images = np.frombuffer(frames,np.uint8).reshape(4,480,640)
    free = list(range(4))
    """Project a 48 mm tag onto synthetic IR. Only the detector's pose reaches policy."""
    import cv2
    cv2.setNumThreads(1)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary,0,160)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    detector = cv2.aruco.ArucoDetector(dictionary,params)
    K = np.array([[605.,0.,320.],[0.,605.,240.],[0.,0.,1.]])
    B = np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
    points = .024*np.array([[-1.,1.,0.],[1.,1.,0.],[1.,-1.,0.],[-1.,-1.,0.]])
    square = np.float32([[0,0],[159,0],[159,159],[0,159]])
    last = None
    idx = 0
    def detect(k,x):
        nonlocal last, idx
        if freeze_tick is not None and k>=freeze_tick:
            time.sleep(.100)
        cam = B@x[3:12].reshape(3,3).T
        R = cam@x[15:24].reshape(3,3)
        p = cam@(x[12:15]-x[:3])+.065*R[:,2]
        corners = (points@R.T+p)@K.T
        target = np.float32(corners[:,:2]/corners[:,2:])
        M = cv2.getPerspectiveTransform(square,target)
        ir = cv2.warpPerspective(marker,M,(640,480),borderValue=225)
        if idx%2==0:
            if select.select([rec.rx],[],[],0)[0]:
                free.extend(rec.recv(4))
            if free:
                slot = free.pop()
                images[slot] = ir
                rec.send(bytes([slot]))
        idx += 1
        corners, ids, _ = detector.detectMarkers(ir)
        if ids is None or 0 not in ids:
            raise ValueError('tag missing')
        ok, rvec, tvec = cv2.solvePnP(points,corners[0],K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or tvec[2,0]<=0:
            raise ValueError('pose invalid')
        # Simulate a millimetre depth sample at the centre, as in the field sensor.
        position = B.T@tvec.ravel()*(round(p[2],3)/tvec[2,0])
        quat = np.roll(Rotation.from_matrix(B.T@cv2.Rodrigues(rvec)[0]).as_quat(),1)
        if (last is None and quat[0]<0) or (last is not None and quat@last<0):
            quat = -quat
        last = quat
        return np.concatenate([position,quat,[1000*np.linalg.norm(position-B.T@p)]])
    return detect


def recorder(sock, cpu, path, frames):
    images = np.frombuffer(frames,np.uint8).reshape(4,480,640)
    os.sched_setaffinity(0,{cpu})
    os.nice(10)
    import cv2
    cv2.setNumThreads(1)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),15.,(640,480),False)
    if not writer.isOpened():
        raise RuntimeError('video writer')
    try:
        sock.send(b'ready')
        while True:
            data = sock.recv(1)
            if data == b'!':
                return
            writer.write(images[data[0]])
            sock.send(data)
    finally:
        writer.release()
