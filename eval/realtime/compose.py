"""Wall-indexed replay. Camera pane only shows completed observations the controller received."""
from timeline import Run, FPS, BASE
from pathlib import Path
from functools import lru_cache
import sys,json,math,time
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as iio
cv2.setNumThreads(1)
x=Run(sys.argv[1]); s=x.s; r=x.r; out=x.path
W,H=1920,1080
ink='#0b141e';panel='#142435';fg='#f1f6fa';hint='#aec0d2';line='#33475c'
jade='#60e6be';orange='#ffca70';sky='#8cbfff';white='#ffffff'
@lru_cache(None)
def font(n,w='r'):
    if w=='m':return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',n)
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if w=='b' else 'Regular')+'.ttc',n,index=1)
def txt(d,xy,text,n,col=fg,w='r',anchor='lm',width=None):
    f=font(n,w)
    if width and d.textlength(text,font=f)>width:
        f=font(int(n*width/d.textlength(text,font=f)),w)
    d.text(xy,text,font=f,fill=col,anchor=anchor)
def at(seq,t): return max(i for i,k in enumerate(seq) if k[0]<=t)
def clock(t): return f'{int(t//60):02d}:{t%60:07.4f}'
delta=next(e['params'] for e in x.bridge if e.get('action')=='adjust_stance')
eff=[e['evidence'] for e in x.bridge if e['event']=='effect']
def norm(v):return math.hypot(*v['xy_error_mm'])
a=x.plan['out']['wall_s'];b=x.prep['out']['wall_s']
rise=x.ev('verify_lift')[0]['out']['rise_m']*100
lift=x.ev('lift_tray')[0]['out']['lifted_cm']
seq=[
(0,'ASTRA   /   01','지시를 읽고 운반 계획을 세웁니다','“캔을 트레이에 올리고 손잡이를 잡아','캔을 넘어뜨리지 않고 이동해라.”'),
(x.cap,'CaP','캔의 위치를 확인합니다','머리 카메라로 두 태그를 찾고','오른손을 준비 자세로 옮깁니다.'),
(x.found,'CaP','캔 옆으로 접근합니다','엄지를 편 상태로 손을 뻗고','손가락이 먼저 닿는지 확인합니다.'),
(x.close,'CaP','캔을 감싸고 접촉을 확인합니다','엄지를 캔 쪽으로 돌린 뒤','손가락을 차례로 닫습니다.'),
(x.grab,'CaP','손과 캔이 함께 올라가는지 봅니다','모의 촉각과 손가락 위치로','다섯 손가락의 지지를 확인했습니다.'),
(x.rise,'CaP','트레이 쪽으로 이동합니다',f'캔을 {rise:.1f} cm 들어 올렸습니다.','손의 접촉을 유지하며 위치를 바꿉니다.'),
(x.over,'CaP','캔을 트레이 중앙으로 옮깁니다','손 안에서 캔이 기운 만큼 보정하고','트레이에 닿을 때까지 내립니다.'),
(x.lower,'CaP','캔을 세운 채 손을 뺍니다','바닥 접촉을 확인했습니다.','엄지부터 풀어 캔을 놓습니다.'),
(x.release,'CaP','캔이 똑바로 섰는지 확인합니다','팔을 거두고 카메라로 캔의 높이와','트레이 중심에서의 거리를 확인합니다.'),
(x.place,'ASTRA   /   02','SteadyTray의 인수 조건을 맞춥니다',f'트레이 정렬 오차가 {norm(x.dec["observation"]):.1f} mm입니다.','현재 관측을 바탕으로 보정을 요청합니다.'),
(x.answer,'CaP','Astra가 정한 만큼 이동합니다',f'뒤로 {abs(delta[0]):.1f} mm, 오른쪽으로 {abs(delta[1]):.1f} mm', '이동 전에 새 관측으로 지시를 확인합니다.'),
(x.align,'CaP','양쪽 손잡이에 손을 맞춥니다',f'보정 직후 위치 오차는 {norm(eff[0]):.2f} mm입니다.', '두 손목이 손잡이에 닿도록 정렬합니다.'),
(x.grip-5.2,'CaP','손잡이를 감싸고 지지를 확인합니다','트레이를 책상에 둔 채 양손을 닫고','각 손잡이에 닿은 링크 수를 확인합니다.'),
(x.policy,'STEADYTRAY','전신 제어를 넘겨 트레이를 듭니다',f'전환 직전 정렬 오차는 {norm(eff[-1]):.1f} mm입니다.','2초 동안 팔 제어를 단계적으로 넘깁니다.'),
(x.walk,'STEADYTRAY','균형을 유지하며 후진합니다',f'트레이를 {lift:.1f} cm 들어 올렸습니다.','두 손의 접촉과 캔의 기울기를 감시합니다.'),
(x.stop,'STEADYTRAY','정지하고 캔의 상태를 확인합니다','속도 목표를 0으로 바꿨습니다.','트레이와 캔이 안정적인지 확인합니다.')]
if x.search:
    seq.append((x.search,'CaP   /   WALK','잘린 캔 태그를 다시 찾습니다','트레이 태그를 기준으로 오른쪽으로','약 6 cm 이동하고 두 번 확인합니다.'))
if r.get('walks'):
    import bisect
    samples=r['monitor']
    sample_times=[e['t'] for e in samples]
    disp=lambda a,plus,minus: f"{plus if a>=0 else minus} {abs(a):.1f} mm"
    seq=[(t,actor,title,disp(delta[0],"앞","뒤")+"  ·  "+disp(delta[1],"왼쪽","오른쪽"),a2)
         if t==x.answer else (t,actor,title,a1,a2) for t,actor,title,a1,a2 in seq]
if x.recovery:
    seq.extend([(x.fault,'ASTRA   /   RECOVERY','팔을 뻗기 전에 멈췄습니다',
                 '캔이 오른팔 작업 범위 끝에 있어','모니터가 Astra에 복구를 요청합니다.'),
                (x.recovery['wall'],'CaP   /   WALK','옆으로 한 걸음씩 옮깁니다',
                 '책상 끝이 보이지 않아 전진을 막고','옆으로 이동한 뒤 캔을 다시 찾습니다.')])
    seq=[(t,k.replace('ASTRA   /   02','ASTRA   /   03'),title,a1,
          f"약 {abs(r['walks'][0]['goal'][1])*100:.1f} cm 이동하고 두 번 확인합니다." if t==x.search else a2)
         for t,k,title,a1,a2 in seq]
seq.sort()
def accent(k):return orange if k.startswith('ASTRA') else sky if k.startswith('STEADY') else jade
@lru_cache(None)
def base(sc,ci):
    t,actor,title,a1,a2=seq[sc]; c=accent(actor)
    f=Image.new('RGB',(W,H),ink);d=ImageDraw.Draw(f)
    d.rounded_rectangle((32,31,45,74),4,fill=c)
    txt(d,(63,50),'SteadyTray',39,fg,'b')
    txt(d,(327,52),'G1   /   MuJoCo',25,hint,'m')
    txt(d,(638,52),'실시간 실행 기록   ·   1.0×',24,c,'b')
    txt(d,(1040,53),'실제 경과',23,hint,'b')
    txt(d,(1480,53),'물리 시간',23,hint,'b')
    d.rectangle((1336,104,1887,943),fill=panel)
    txt(d,(1359,131),'머리 카메라',25,fg,'b')
    txt(d,(1863,133),'RGB-D   /   30 Hz',20,hint,'m','rm')
    d.line((1358,626,1864,626),line,2)
    txt(d,(1359,665),actor,24,c,'b')
    txt(d,(1359,715),title,31,fg,'b',width=509)
    txt(d,(1359,767),a1,25,hint,width=507)
    txt(d,(1359,806),a2,25,hint,width=507)
    d.rounded_rectangle((1357,846,1866,921),10,fill=ink)
    for j,(p,lbl) in enumerate(x.chap):
        a=32+1856*j/len(x.chap);e=32+1856*(j+1)/len(x.chap)-8
        d.rectangle((a,973,e,979),fill=jade if j<ci else line)
        txt(d,((a+e)/2,1019),lbl,23,fg if j==ci else hint,'b' if j==ci else 'r','mm')
    return f
def build(i):
    j=x.idx[i];t=s['wall'][j]; u=s['sim'][j];sc=at(seq,t);ci=at(x.chap,t)
    actor=seq[sc][1];c=accent(actor)
    f=base(sc,ci).copy()
    d=ImageDraw.Draw(f)
    f.paste(Image.open(out/'view'/f'{i:05d}.jpg'),(32,104))
    txt(d,(1420,51),clock(t),34,fg,'m','rm')
    txt(d,(1872,51),clock(u),34,fg,'m','rm')
    k=int(s['cam'][j])
    if k>=0:
        v=r['frames'][k]
        eye=cv2.imread(str(out/'cam'/f'{k:05d}.jpg'))
        eye=cv2.resize(eye,(552,414),interpolation=cv2.INTER_AREA)
        f.paste(Image.fromarray(cv2.cvtColor(eye,cv2.COLOR_BGR2RGB)),(1336,159))
        for tid,(xx,yy) in v['points'].items():
            col=orange if tid=='0' else jade
            xx,yy=int(xx*552/640)+1336,int(yy*414/480)+159
            rad=min(20,xx-1337,1886-xx,yy-160,571-yy)
            if rad>0:
                for wid,co in [(5,ink),(3,col)]:
                    d.ellipse((xx-rad,yy-rad,xx+rad,yy+rad),outline=co,width=wid)
        for xx,tid,label,col in [(1357,'0','캔',orange),(1438,'1','트레이',jade)]:
            d.ellipse((xx,594,xx+13,607),fill=col if tid in v['points'] else line)
            txt(d,(xx+22,599),label,21,fg if tid in v['points'] else hint,'b')
        txt(d,(1864,599),f"탐지 {v['detect_ms']:.1f} ms   ·   촬영 후 {(t-v['sim'])*1000:.0f} ms",20,hint,'r','rm',width=307)
    if actor.startswith('ASTRA'):
        origin=0 if t<x.cap else x.place
        done=t>=x.plan['wall'] and t<x.cap
        line1='초기 계획 수신' if done else '계획 추론 중' if origin==0 else '보정 추론 중'
        line2=f'{a if done else t-origin:.2f} s'
        if x.recovery and x.fault<=t<x.recovery['wall']:
            line1,line2='복구 추론 중',f'{t-x.fault:.2f} s'
    elif t>=x.policy:
        p=r['commands'][max(0,int(s['packet'][j])-1)]
        if t<x.walk: line1,line2='팔 전환 비율',f'{100*p["w"]:.0f} %'
        elif t<x.stop: line1,line2=f'정책 추론 {p["infer_ms"]:.1f} ms',f'캔 기울기 {s["tilt"][j]:.1f}°'
        else: line1,line2='캔 안착 유지',f'후진 {r["commands"][0]["pelvis_xy"][0]-s["positions"][j][0]:.3f} m'
    elif t>=x.align:
        L,R=s['contacts'][j]
        line1,line2='손잡이 접촉 수',f'왼쪽 {L}    오른쪽 {R}'
    elif t>=x.answer: line1,line2='보정 추론 완료',f'{b:.2f} s'
    elif t>=x.grab: line1,line2='캔 기울기 · 모의 측정',f'{s["tilt"][j]:.1f}°'
    else: line1,line2='계획 추론 시간',f'{a:.2f} s'
    if r.get("walks") and any(e['start']<=u<=e['end'] for e in r["walks"]):
        index=bisect.bisect_right(sample_times,u)-1
        if index>=0 and u-sample_times[index]<.04:
            obs=samples[index]
            line1="손가락 접촉  "+str(len(obs['fingers']))+" / 5" if obs['held'] else "골반 각속도"
            line2=f"캔 기울기 {s['tilt'][j]:.1f}°" if obs['held'] else f"{np.linalg.norm(obs['omega']):.3f} rad/s"
    txt(d,(1375,882),line1,23,hint,'b',width=247)
    txt(d,(1848,882),line2,27,c,'b','rm',width=225)
    off=32+1856*ci/len(x.chap)
    end=x.chap[ci+1][0] if ci+1<len(x.chap) else r['wall']
    pos=off+(1856/len(x.chap)-8)*min(1,max(0,(t-x.chap[ci][0])/(end-x.chap[ci][0])))
    d.rectangle((off,973,pos,979),fill=c)
    return np.asarray(f)
if __name__=='__main__':
    if '--preview' in sys.argv:
        frames=[x.cap*.5,x.found-.7,x.close,x.rise+.8,x.lower+1,x.place+2,x.answer+.7,x.grip-.15,x.walk+2,x.stop+1]
        for k,t in enumerate(frames):
            img=build(int(t*FPS));cv2.imwrite(str(out/f'preview{k}.jpg'),cv2.resize(img,(960,540),interpolation=cv2.INTER_AREA)[:,:,::-1])
    else:
        with iio.get_writer(str(out/'SteadyTray_realtime.mp4'),fps=FPS,codec='libx264',macro_block_size=1,quality=None,
            output_params=['-preset','veryfast','-crf','16','-threads','8','-movflags','+faststart','-pix_fmt','yuv420p']) as writer:
            for i in range(x.n):
                if i%300==0: print(i,flush=True)
                writer.append_data(build(i))
