"""Run with the SDK installed. No transport is created in these tests."""
import io
import gc
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC
from observe import HERE,Observer,replay,decode,record,live,complete_stream,capture

LOG=HERE.parent/'logs/1221_195216'


class TestShadow(unittest.TestCase):
    def test_crc_mode_and_reordering(self):
        m=unitree_hg_msg_dds__LowState_()
        m.mode_machine=5
        crc=CRC()
        m.crc=crc.Crc(m)
        self.assertEqual(decode(m,crc,0xffffffff),0)
        self.assertEqual(decode(m,crc,0),3)
        self.assertEqual(decode(m,crc,1),3)
        m.motor_state[2].q=1.
        self.assertEqual(decode(m,crc,None),1)
        m.mode_pr=1
        m.crc=crc.Crc(m)
        self.assertEqual(decode(m,crc,None),2)
        m.mode_pr=0
        m.motor_state[0].motorstate=1
        m.crc=crc.Crc(m)
        self.assertEqual(decode(m,crc,None),4)

    def test_invalid_input(self):
        sample=next(replay(LOG/'steady_preflight.npz'))[2]
        for load in (False,True):
            o=Observer(load)
            try:
                self.assertEqual(o.step(sample,.002)[0],0)
                for start in [0,29,58,87,91]:
                    bad=sample.copy()
                    bad[start]=np.nan
                    code,y=o.step(bad,.002)
                    self.assertEqual(code,1)
                    self.assertTrue(np.isnan(y[12:]).all())
                for gap in (0.,-.1,.21,float('inf')):
                    self.assertEqual(o.step(sample,gap)[0],1)
                with self.assertRaises(ValueError):
                    o.step(sample[:-1],.002)
            finally:
                o.close()

    def test_offline_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as out,redirect_stdout(io.StringIO()):
            p=Path(out)/'check.npz'
            result=record(replay(LOG/'steady_transition.npz'),p,False)
            self.assertFalse(result['authorized'])
            self.assertEqual(result['counts']['support uncertain'],13)
            self.assertAlmostEqual(result['stationary_drift_s'],1.511507,places=5)
            with np.load(p) as f:
                self.assertTrue(np.isnan(f['projection'][f['drift_alarm']]).all())
                self.assertTrue(np.isfinite(f['projection'][f['status']==0]).all())
            self.assertEqual(len(list(replay(p))),77)
            with self.assertRaises(FileExistsError):
                record([],p,False)
            with self.assertRaises(RuntimeError):
                record([],Path(out)/'empty.npz',False)

    def test_fake_reader(self):
        sample=next(replay(LOG/'steady_preflight.npz'))[2]
        msg=unitree_hg_msg_dds__LowState_()
        msg.mode_machine=5
        for i in range(29):
            m=msg.motor_state[i]
            m.q,m.dq,m.tau_est=map(float,sample[[i,i+29,i+58]])
        msg.imu_state.quaternion=sample[87:91].tolist()
        msg.imu_state.gyroscope=sample[91:].tolist()
        msg.crc=CRC().Crc(msg)
        with patch('unitree_sdk2py.core.channel.ChannelFactoryInitialize') as init, \
             patch('unitree_sdk2py.core.channel.ChannelSubscriber') as sub:
            sub.return_value.Read.return_value=msg
            g=live('mock0',5,'sdk')
            _,tick,x,status=next(g)
            self.assertEqual(status,0)
            np.testing.assert_allclose(x,sample)
            self.assertEqual(next(g)[3],3)
            msg.motor_state[4].q+=.001
            msg.crc=CRC().Crc(msg)
            self.assertEqual(next(g)[3],0)
            g.close()
            init.assert_called_once_with(0,'mock0')
            sub.return_value.Close.assert_called_once()
        with tempfile.TemporaryDirectory() as out,redirect_stdout(io.StringIO()):
            for gap,ok in [(.002,True),(.006,False)]:
                result=record([(0,0,x,0),(gap,1,x,0)],Path(out)/f'{gap}.npz',False)
                self.assertEqual(complete_stream(result,.002),ok)
                self.assertFalse(complete_stream(result,10))

    def test_buffer_and_rejection(self):
        sample=next(replay(LOG/'steady_preflight.npz'))[2]
        previous=gc.isenabled()
        def broken():
            yield (0,0,sample,0)
            raise ValueError('read error')
        with self.assertRaises(ValueError):
            capture(broken())
        self.assertEqual(gc.isenabled(),previous)
        with tempfile.TemporaryDirectory() as out,redirect_stdout(io.StringIO()):
            stream=[(0,100,sample,0),(.001,100,sample,0),(.002,103,sample,0)]
            info=record(stream,Path(out)/'sample.npz',False,.65,buffered=True)
            self.assertEqual(info['missed_ticks'],2)
            self.assertEqual(info['same_tick_samples'],1)
            self.assertEqual(info['tick_coverage'],.5)
            self.assertFalse(complete_stream(info,.002))
            self.assertFalse(info['authorized'])
        for v in [-1.,1.01,float('nan')]:
            with self.assertRaises(ValueError):
                Observer(False,v)

    def test_deferred_frames(self):
        from observe import unpack,deferred_messages
        m=unitree_hg_msg_dds__LowState_()
        m.mode_machine=5
        m.tick=11
        m.crc=CRC().Crc(m)
        raw=m.serialize()
        m.motor_state[3].q=1
        bad=m.serialize()
        m.crc=CRC().Crc(m)
        changed=m.serialize()
        packets=[raw,raw,bad,changed]
        frames=[(1.+i*.001,frame) for i,frame in enumerate(packets)]
        with patch('observe.raw_frames',return_value=iter(frames)):
            rows=list(unpack(deferred_messages(None,1)))
        self.assertEqual([r[0] for r in rows],[t for t,_ in frames])
        self.assertEqual([r[3] for r in rows],[0,3,1,0])
        self.assertEqual(rows[-1][2][3],1.)
        for iface in ('','a/b','eth0"'):
            with self.assertRaises(ValueError):
                next(live(iface,1))

    def test_pd_replay(self):
        from transition import audit
        report=audit(LOG/'steady_transition.npz',False)
        self.assertEqual(report['sent'],76)
        self.assertEqual(report['compared'],51)
        self.assertEqual(report['stop'],'displacement')
        self.assertFalse(report['authorized'])
        sample=next(replay(LOG/'steady_preflight.npz'))[2]
        o=Observer(False,.65)
        try:
            packet=np.zeros((29,5))
            packet[:,4]=sample[58:87]
            self.assertEqual(o.step(sample,.002,packet)[0],0)
            packet[0,2]=-1.
            self.assertEqual(o.step(sample,.002,packet)[0],1)
            packet[0,2]=np.nan
            self.assertEqual(o.step(sample,.002,packet)[0],1)
            with self.assertRaises(ValueError):
                o.step(sample,.002,packet[:28])
        finally: o.close()

    def test_ankle_pressure_survives_reallocation(self):
        from transition import audit
        for loaded in (False,True):
            info=audit(LOG/'steady_transition.npz',loaded)
            self.assertFalse(info['authorized'])
            fixed=info['fixed_pitch_reference']
            self.assertEqual(fixed['accepted_prefix'],40)
            self.assertLess(fixed['refused_s'],fixed['old_limit_s'])
            self.assertLess(fixed['old_limit_s'],info['stop_s'])
            for name in ('level_reference','fixed_pitch_reference'):
                check=info[name]
                self.assertGreaterEqual(max(map(abs,check['demand_at_refusal_Nm'])),18.)
                self.assertLess(max(check['prefix_peak_Nm']),18.)
                self.assertLessEqual(max(check['including_refused_projection_peak_Nm']),18.000001)
                self.assertGreater(check['old_limit_hits'],0)

    def test_reserve_only_for_packets(self):
        sample=next(replay(LOG/'steady_preflight.npz'))[2]
        a,b=Observer(False,.65),Observer(False,.65,True)
        try:
            self.assertEqual(b.ankle_budget,18.)
            np.testing.assert_array_equal(a.step(sample,.002)[1],b.step(sample,.002)[1])
        finally:
            a.close()
            b.close()

    def test_transport_independence(self):
        import subprocess
        imports=subprocess.check_output(['nm','-Du',str(HERE/'observer.so')])
        self.assertFalse(any(symbol in imports for symbol in (b'dds_',b'sendto',b'socket',b'mj_step')))
        src=(HERE/'observe.py').read_text()
        self.assertTrue('rt/lowstate' in src)
        self.assertFalse(any(name in src for name in ['LowCmd','ChannelPublisher','rt/lowcmd','MotionSwitcher']))


if __name__=='__main__':
    unittest.main()
