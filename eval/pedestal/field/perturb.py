"""Paired MuJoCo experiments only. Compare bounded correction with a fixed segment."""
import argparse
from pathlib import Path

from slip import test, mj, np, ease


class FootOdometry:
    """Track motion opposite to the lowest sole points from joint angles and orientation."""
    def __init__(self, model, joint_addresses):
        self.model, self.fk = model, mj.MjData(model)
        self.joints = joint_addresses
        self.fk.qpos[:3] = 0
        feet = [model.body(side+"_ankle_roll_link").id for side in ("left", "right")]
        select = np.isin(model.geom_bodyid, feet) & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
        self.links = model.geom_bodyid[select]
        self.points = model.geom_pos[select]
        assert len(self.points) == 8
        self.prev = None
        self.xy = np.zeros(2)

    def update(self, joints, quat):
        d = self.fk
        d.qpos[3:7] = quat
        d.qpos[self.joints] = joints
        mj.mj_kinematics(self.model, d)
        points = d.xpos[self.links] + np.einsum('nij,nj->ni',
                    d.xmat[self.links].reshape(-1, 3, 3), self.points)
        weights = np.exp(-(points[:, 2] - points[:, 2].min()) / .0005)
        weights /= weights.sum()
        if self.prev is not None:
            last, w = self.prev
            self.xy += ((w + weights)/2) @ (last[:, :2] - points[:, :2])
        self.prev = points, weights
        return self.xy.copy()


class Experiment:
    def __init__(self, args):
        self.args = args
        self.last_view = None
        self.filtered_y = 0.
        self.log = []

    def setup(self, model, joints):
        self.odom = FootOdometry(model, joints)

    def side_force(self, t):
        return self.args.push if self.args.onset <= t < self.args.onset+.2 else 0.

    def sample(self, t, cmd, view, joints, quat):
        if not (self.args.onset <= t < self.args.onset + self.args.dropout):
            self.last_view = view.copy()
        if t >= 4:
            xy = self.odom.update(joints, quat)
            self.filtered_y += .095 * (xy[1] - self.filtered_y)
            w,x,y,z = quat
            yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            if t == 4:self.heading = yaw
            yaw -= self.heading
            if self.args.feedback:
                width = self.args.brake
                cmd[0] = -self.args.speed*ease((t-4)/.5)*ease((6.75+width/2-t)/width)
                gain = self.args.gain
                correction = np.clip(-gain*self.filtered_y, -.20, .20)
                cmd[1] = correction * ease((t-4)/.5)*ease((7+self.args.tail-t)/.5)
                cmd[2] = np.clip(-self.args.turn*yaw, -.45, .45) * ease((t-4)/.5)*ease((7+self.args.tail-t)/.5)
            self.log.append([t, *xy, *cmd, yaw])
        return cmd, self.last_view

    def result(self, data):
        log = np.array(self.log).reshape(-1,7)
        result = dict(onset=self.args.onset, push=self.args.push, dropout=self.args.dropout, feedback=self.args.feedback,
                      turn=self.args.turn, tail=self.args.tail, brake=self.args.brake,
                      gain=self.args.gain, settle_mm=1000*np.ptp(data[-50:,6:8],axis=0).max())
        if len(log):
            np.savetxt(self.args.output/(self.args.name+'.odom.csv'), log, delimiter=',',
                       header='t,est_x,est_y,vx,vy,wz,yaw',comments='',fmt='%.7f')
            # Absolute coordinates are used only for retrospective scoring.
            y = 1000*(np.interp(log[:,0],data[:,0],data[:,7])-data[400,7])
            result.update(yaw=np.degrees(log[-1,6]), max_abs_y_mm=abs(y).max(), odom_error_y_mm=abs(y-1000*log[:,2]).max())
        return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('case')
    p.add_argument('name')
    p.add_argument('output', type=Path)
    p.add_argument('--feedback', action='store_true')
    p.add_argument("--pad", type=float)
    p.add_argument("--stiff", type=float, default=1.)
    p.add_argument("--speed", type=float, default=.30)
    p.add_argument("--turn", type=float, default=0.)
    p.add_argument("--tail", type=float, default=0.)
    p.add_argument("--brake", type=float, default=.5)
    p.add_argument('--gain', type=float, default=1.5)
    p.add_argument('--onset', type=float, default=5.1)
    p.add_argument('--push', type=float, default=0.)
    p.add_argument('--dropout', type=float, default=0.)
    p.add_argument('--force', type=float, default=0.)
    p.add_argument('--lag', type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    test(args.case, args.name, speed=args.speed, y=.182, thumb=.9, curl=.2, duration=10, index=.24,
         lag=args.lag, force_start=args.onset, stiff=args.stiff, force=args.force, pad=args.pad, record=False, output=args.output, experiment=Experiment(args))
