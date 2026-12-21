"""1x replay of a saved simulation trajectory. No interpolation of physical states."""
import sys
import json
import argparse
from pathlib import Path
import tempfile
import imageio.v2 as iio
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw

root=Path(__file__).resolve().parent.parent.parent
sys.path.insert(0,str(root.parent))
import capture_grip
from movie import font

case='center_731'
out=Path(__file__).resolve().parent
with np.load(out/'example.npz') as log:
    assert log['status']==43
    data=log['log']
    frames=log['qpos']
    trip=np.flatnonzero(log['sensing'][:,11])[0]
    assert log['sensing'][trip,11]==8
    at = trip*.002
setup=argparse.Namespace(**json.loads(str(np.load(root.parent/'transfer_ab/grips'/f'{case}.npz')['setup'])))
with tempfile.TemporaryDirectory() as td:
    xml=Path(td)/'scene.xml'
    capture_grip.build(setup,xml)
    m=mj.MjModel.from_xml_path(str(xml))
m.vis.global_.offwidth=800
m.vis.global_.offheight=528
m.vis.quality.offsamples=1
m.vis.quality.shadowsize=1024
cam=mj.MjvCamera()
d=mj.MjData(m)
d.eq_active[m.equality('base_weld').id]=0
mint='#65E5C0'
blue='#8FC1FF'
grey='#A7BDCC'
cam.lookat[:]=[.21,.02,.84]
cam.distance,cam.azimuth,cam.elevation=1.39,113,-11
end=data[-1,0]
gold='#FFC969'
with mj.Renderer(m,528,800) as renderer, iio.get_writer(str(out/'desk_return.mp4'),fps=25,codec='libx264',quality=None,
     output_params=['-preset','veryfast','-crf','18','-threads','1','-movflags','+faststart']) as video:
    for k in range(0,len(frames),2):
        d.qpos[:]=frames[k]
        mj.mj_forward(m,d)
        renderer.update_scene(d,cam)
        img=Image.new('RGB',(1280,720),'#0B1824')
        img.paste(Image.fromarray(renderer.render()),(24,94))
        draw=ImageDraw.Draw(img)
        def text(x,y,words,n,c='white',anchor='lm'):
            draw.text((x,y),words,font=font(n),fill=c,anchor=anchor)
        i=k*10
        t,x,y,z,gap,roll,dx,dy,l,r,n,grip,tray,bottle,shift,ta,tb,w=data[i,:18]
        stage=('WBC로 트레이 들기' if t<1.75 else '양발 지지 확인' if t<2.6 else
               'SteadyTray로 인계' if i<trip else '카메라 지연 감지  ·  WBC 복귀' if t<at+.4 else
               '양손으로 내려놓기' if data[i,63]<100 else '책상 지지 확인 중  ·  파지 유지')
        color=gold if i>=trip else mint
        text(24,46,'G1    /    '+stage,31,color)
        text(1255,46,f'MuJoCo  1×     ·     1.342 kg     ·     {t:.2f} s',23,grey,'rm')
        text(856,113,'트레이 상승량',22,grey)
        text(1250,113,f'{z:.1f} mm',26,mint,'rm')
        def point(j):
            return 890+345*data[j,0]/end,303-2.1*data[j,3]
        for h in [0,30,60]:
            yy=303-2.1*h
            draw.line((890,yy,1235,yy),fill='#2a4357')
            text(880,yy,str(h),15,grey,'rm')
        if i>=trip:
            xx=point(trip)[0]
            draw.line((xx,152,xx,310),fill=gold,width=2)
            text(xx+8,214,'지연',15,gold)
        pts=[point(j) for j in range(0,i+1,5)]
        if len(pts)>1: draw.line(pts,fill=mint,width=3)
        for sec in [0,2,4,6]:
            text(890+345*sec/end,324,f'{sec}s',15,grey,'mm')
        for num,(label,value,c) in enumerate([
                ('카메라',f'{data[i,44]:.0f} ms' if i<trip else '지연  ·  입력 차단',color),
                ('좌우 발목 피치',f'{ta:+.1f} / {tb:+.1f} Nm',blue),
                ('병 기울기',f'{bottle:.2f}°',blue),
                ('책상 지지력',f'{n:.1f} N',mint),
                ('양발 지지력',f'{l:.0f} / {r:.0f} N',grey)]):
            text(854,380+num*53,label,21,grey)
            text(1252,380+num*53,value,23,c,'rm')
        draw.rectangle((24,646,1256,651),fill='#2a4357')
        draw.rectangle((24,646,24+1232*t/end,651),fill=color)
        text(24,683,'책상 731 mm    ·    제어 500 Hz    ·    정책 50 Hz    ·    모의 명령 지연 4 ms    ·    합성 카메라 30 Hz',20,grey)
        text(1254,683,'실기 송신 없음',19,mint,'rm')
        video.append_data(np.asarray(img))
