"""Compose the narrated-by-captions MuJoCo replay. Run with system Python + Pillow."""
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont
from timeline import FPS, W,H,SW,SH,ROOT, pose, schedule,take,smooth, np,Path,sys,lru_cache
from soundtrack import music

bg='#08131f'
navy='#102234'
edge='#293e50'
ice='#f1f7fd'
mid='#adc3d4'
mint='#57e8c3'
gold='#ffca69'
red='#ff917e'
sky='#7cc8ff'
seq=list(schedule())
first={c.id:i for i,(c,k,t) in enumerate(seq) if k==0}
sections=['begin','thumb','grasp','force']
titles=['물체 교체','엄지 이상','파지 보정','운반 보정']
raw=Path(sys.argv[1])
seen={}
images=[]
for i,(c,k,t) in enumerate(seq):
    files=[]
    for j in range(len(c.names)):
        name,s,a=take(c,t,j)
        wh=(W,H) if len(c.names)==1 else (SW,SH)
        key=(name,round(s,6),tuple(a),wh)
        files.append(seen.setdefault(key,raw/f'{i:05d}-{j}.jpg'))
    if c.id=='again': # replay the normal baseline alongside attempt two
        files[0]=images[first['thumb']+k][0]
    images.append(files)

def read(name):
    return json.loads((ROOT/name).read_text())
def table(name):
    return np.genfromtxt(ROOT/name,delimiter=',',names=True)
walk=table('online/transport.csv')
reviews=read('online/monitor.json')
logs=[table(f'feedback/carry/{j},8,4.5/transport.csv') for j in range(2)]
report=[read(f'feedback/carry/{j},8,4.5/transport.json') for j in range(2)]
adj=read('feedback/carry/1,8,4.5/corrections.json')
grip=[dict(np.load(ROOT/f'film/grip{j}/contact.npz')) for j in range(2)]
assert len(reviews)==368 and all(r['decision']=='eligible' for r in reviews)
def latest(log,t):
    return max(0,np.searchsorted(log,t+1.e-7,side='right')-1)

@lru_cache(None)
def font(size,kind):
    if kind=='num':
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',size)
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+kind+'.ttc',size,index=1)

def label(x,y,s,size=22,color=ice,kind='Bold',anchor='lm',limit=1250):
    f=font(size,kind)
    while d.textlength(s,font=f)>limit:
        size-=1
        f=font(size,kind)
    d.text((x,y),s,font=f,fill=color,anchor=anchor)

def bar(x,y,w,h,f,color):
    d.rectangle((x,y,x+w,y+h),fill=edge)
    if f>0:
        d.rectangle((x,y,x+w*min(1,f),y+h),fill=color)

def box(x,y,s,color=ice):
    w=d.textlength(s,font=font(18,'Bold'))+30
    d.rounded_rectangle((x,y,x+w,y+37),radius=6,fill=bg)
    label(x+15,y+17,s,18,color)

def clock(i):
    return f'{i//FPS//60:02d}:{i//FPS%60:02d}'

def header(i,ch):
    d.line([(28,38),(35,38),(40,26),(48,49),(54,33),(59,38),(67,38)],fill=mint,width=4,joint='curve')
    label(79,35,'SteadyTray',26)
    label(239,36,'MuJoCo',19,mid,'Medium')
    for j,title in enumerate(titles):
        x=367+183*j
        col=mint if ch==j else mid
        label(x,38,'0'+str(j+1),17,col,'num')
        label(x+33,36,title,21,col)
        if ch==j:d.rectangle((x,69,x+119,73),fill=mint)
    label(1246,38,clock(i)+' / '+clock(len(seq)),18,mid,'num','rm')

def footer(i,c,t,text):
    d.line((0,594,1280,594),fill=edge)
    label(38,649,text,30,ice,limit=967)
    d.line((1036,619,1036,684),fill=edge,width=2)
    speed='정지 화면' if not c.speed else f'{c.speed:g}×'
    label(1060,633,'재생',17,mid)
    label(1242,633,speed,20,mint,anchor='rm')
    label(1060,668,'우측 시간' if c.id in ('thumb','again') else '모의 시간',17,mid)
    label(1242,669,f'{t:05.2f} s',19,ice,'num','rm')
    bar(0,714,1280,6,(i+1)/len(seq),mint)
    for key in sections+['end']:
        x=round(1280*first[key]/len(seq))
        d.rectangle((x-2,714,x+2,719),fill=bg)

def info(stage,title,a,b,status,caption,col=mint):
    d.rectangle((928,74,1279,593),fill=navy)
    x=957
    label(x,123,stage,19,col,limit=293)
    label(x,184,title,35,limit=296)
    d.line((x,232,1250,232),fill=edge,width=2)
    for y,(key,val) in zip([269,391],[a,b]):
        label(x,y,key,19,mid,'Medium')
        label(x,y+47,val,31,limit=295)
    d.rounded_rectangle((x,506,1250,563),8,fill=bg)
    d.ellipse((975,530,985,540),fill=col)
    label(1000,533,status,20,col,limit=238)
    return caption

def single(c,t):
    key=c.id
    if key=='begin':
        return info('언어 지시  /  작업 목표','세워서 옮기기',('첫 단계  ·  CaP','물체를 중앙에 놓기'),('다음 단계  ·  SteadyTray','트레이 들고 후진'),'인계 조건 확인 필요','원통을 트레이에 세워 놓고, 쓰러뜨리지 않고 뒤로 운반합니다.',sky)
    if key=='switch':
        n=int(t>=4.74)+int(t>=5.04)
        change=t>=4.68
        box(24,96,'교체 후   Ø 100 mm' if change else '교체 전   Ø 80 mm',gold if change else ice)
        return info('시각 감시  /  RGB-D','물체 교체' if change else '추론 중 재관측',('원통 지름  ·  시험 설정','80 → 100 mm' if change else '80 mm'),('카메라 확인 주기','300 ms'),f'변화 감지   {n} / 2' if n<2 else '이전 요청 취소','모델이 답을 준비하는 동안 더 큰 원통으로 바꿉니다.',gold if change else sky)
    if key=='cancel':
        return info('시각 감시  /  RGB-D','이전 요청 취소',('교체부터 취소 판정까지','0.36초  ·  모의 시간'),('카메라로 측정한 폭','78.8 → 98.7 mm'),'새 관측으로 재요청','두 번 연속 변화를 감지해 첫 요청을 취소하고, 새 관측을 보냅니다.',gold)
    if key=='json':
        return info('계획 검증  /  Astra','실행 보류',('두 번째 응답','JSON 형식 오류'),('세 번째 요청','계획 재생성 중' if t<26.22 else '응답 수신'),'팔 자세 유지','두 번째 답은 형식 오류로 거절하고, 팔을 멈춘 채 다시 요청합니다.',gold)
    if key=='reach':
        return info('계획 승인  /  Astra','양손 파지 선택',('세 번째 응답','양쪽에서 받치기'),('실행 직전 재확인','지름 100 mm'),'접근 시작','새 물체의 크기를 다시 확인하고 양손으로 접근합니다.')
    if key=='test':
        return info('접촉 감시  /  CaP','양쪽 접촉 확인',('지지 상태 확인 주기','10 ms'),('시험 들기 목표','10 mm'),'위치 맞추기' if t<35.6 else '양손 조이기' if t<36.8 else '시험 들기','먼저 조금만 들어 양손이 원통을 함께 지지하는지 확인합니다.')
    if key=='lift':
        return info('접촉 감시  /  CaP','시험 들기 통과',('처음 들어 올린 높이','8.5 mm'),('파지 단계의 연속 지지','700 ms'),'본격적으로 들어 올림','양손 지지가 유지돼 원통을 트레이보다 높이 들어 올립니다.')
    if key=='transfer':
        return info('접촉 감시  /  CaP','트레이로 이동',('들어 올린 높이','146.9 mm'),('이동 중 양손 지지 확인',f'{min(300,int((t-39.26)*100+1e-6))}회'),'양손 지지 유지','옮기는 동안 손끝과 물체의 상대 높이를 계속 확인합니다.')
    if key=='place':
        return info('배치 확인  /  CaP','받침 확인 후 해제',('트레이 접촉','확인 전' if t<44.02 else '확인 완료'),('양손 상태','지지 중' if t<44.02 else '벌리는 중' if t<45.02 else '분리 완료'),'원통 내리기' if t<44.02 else '트레이가 원통을 지지','트레이가 원통을 받치면 양손을 풉니다.')
    if key=='retract':
        return info('인계 조건  /  배치 결과','중심 오차 확인',('배치 후 중심 오차','4.93 mm'),('다음 동작','몸 위치 맞추기'),'운반 전 재측정 필요','손을 뺀 뒤 원통은 트레이 중심에서 약 5 mm 떨어져 있습니다.')
    if key=='align':
        return info('인계 조건  /  정렬','트레이 앞에 정렬',('중심 오차 허용 기준','15 mm 이내'),('계산에 더하는 불확실성','5 mm'),'보행 후 재확인','트레이 아래로 두 팔이 들어가도록 발을 옮깁니다.')
    if key=='under':
        return info('인계 조건  /  정렬 완료','중심 조건 통과',('정렬 후 오차 + 불확실성','5.06 + 5 mm'),('허용 기준과 비교','10.06 ≤ 15 mm'),'트레이 아래로 진입','받침대가 만든 틈으로 양팔을 넣어 트레이 바닥을 받칩니다.')
    if key=='handoff' or (key=='walk' and t<77.49):
        s=t-70.49
        n=sum(r['ms']<=1000*s+1e-5 for r in reviews)
        r=reviews[n-1] if n else None
        return info('인계 감시  /  SteadyTray','트레이 들어 올리기' if not n else '양팔 지지 확인',('왼손  /  오른손 지지력',f"{r['left_N']:.2f}  /  {r['right_N']:.2f} N" if n else '측정 대기'),('인계 조건 확인  ·  20 ms',f'{n}회 통과' if n else '확인 대기'),'후진 명령' if key=='walk' else '지지 조건 충족' if n else '들기 진행 중','트레이가 받침대에서 떨어지고 양손에 하중이 실리는지 확인합니다.' if key=='handoff' else 'SteadyTray가 후진하는 동안에도 지지와 기울기를 감시합니다.')
    if key=='walk':
        row=walk[latest(walk['t'],t-70.49)]
        return info('운반 결과  /  SteadyTray','후진 후 정지',('최종 후진 거리','52.7 cm'),('현재 트레이 기울기',f"{row['tray_deg']:.2f}°"),'최대 횡이탈  6.87 cm','원통은 넘어지지 않았고, 로봇은 약 17° 틀어진 채 멈췄습니다.')
    if key=='retry':
        return info('실행 전 검사  /  CaP','한 손 파지 차단',('엄지 회전 허용 범위','0.40 ~ 0.70 rad'),('두 차례 측정','모두 약 0.04 rad'),'실패 원인 전달','물체에 닿기 전에 한 손 파지를 취소하고 모델에 원인을 알립니다.',gold)
    if key=='alt':
        return info('다시 선택  /  Astra','양손 파지로 전환',('바뀌지 않은 물체','지름 80 mm'),('제외된 동작','오른손 감싸기'),'두 손으로 접근','같은 크기의 물체라도 엄지를 쓸 수 없어 양손으로 바꿉니다.')
    if key=='contact':
        return info('접촉 감시  /  CaP','두 손으로 지지',('시험 들기 목표','10 mm'),('시험 들기 결과','확인 중' if t<28.94 else '10.6 mm'),'양손 위치 조정' if t<27.04 else '접촉 상태 확인','두 손을 마주 보게 해 원통 양옆을 받칩니다.')
    if key=='altplace':
        return info('실행  /  CaP','양손으로 배치',('들어 올린 높이','149.0 mm'),('목표 위치','트레이 중앙'),'이동 중' if t<33.7 else '내리는 중' if t<35.46 else '손 풀기','한 손으로 잡으려던 원통을 양손으로 옮깁니다.')
    if key=='altdone':
        return info('최종 결과  /  배치 시험','배치 성공',('중심 오차','3.66 mm'),('원통 기울기','0.63°'),'배치까지만 시험','엄지 동작을 제한한 상태에서도 원통이 중앙 가까이 섰습니다.')
    raise ValueError(key)

split_text={
 'thumb':'한 손으로 잡기 전, 두 실험 모두 오른손 엄지를 0.55 rad 돌려 봅니다.',
 'again':'오른쪽은 두 번째 검사에서도 엄지가 거의 돌지 않습니다.',
 'grasp':'같은 원통을 같은 경로로 옮깁니다. 오른쪽만 미끄러짐을 보정합니다.',
 'pull':'아래로 당겨 원통이 손끝보다 0.9 mm 넘게 미끄러지면 손을 조입니다.',
 'save':'왼쪽은 지지를 잃었습니다. 오른쪽은 양손 목표를 각각 3 mm 좁혔습니다.',
 'recover':'보정한 쪽은 양손으로 계속 받쳐 트레이에 내려놓습니다.',
 'gripdone':'배치에는 성공했지만 중심 오차가 커서 운반 조건에는 못 미칩니다.',
 'force':'이번에는 후진 중 트레이에 옆으로 8 N의 힘을 가합니다.',
 'brake':'오른쪽은 양쪽 팔꿈치 각도를 조절하고 후진 속도 명령을 최대 20% 줄입니다.',
 'settle':'두 로봇 모두 서 있습니다. 이제 정지할 때 몸이 얼마나 흔들리는지 봅니다.',
 'score':'마지막 0.5초간 골반의 수평 이동 폭이 20 mm 이내여야 통과합니다.',
}

def split(c,t,j):
    x=j*644
    key=c.id
    d.rectangle((x,74,x+635,119),fill=navy)
    d.rectangle((x,546,x+635,593),fill=navy)
    color=mint if j else mid
    if key in ('thumb','again'):
        color=gold if j else mint
        head=('정상 엄지','엄지 회전 제한')[j]
        note=('첫 검사','재검사')[key=='again'] if j else ('비교 기준','정상 동작 다시 보기')[key=='again']
        name,s,_=take(c,t,j)
        if key=='again' and not j:s=10.98+(t-9.02)
        angle=pose(name,s)[1][47]
        msg='엄지 회전각'
        val=f'{angle:.3f} rad'
        frac=angle/.55
    elif c.names[0]=='grip0':
        stopped=not j and t>=16.87
        if stopped:color=red
        head=('파지 보정 끔','파지 보정 켬')[j]
        note='지지 상실  ·  정지 화면' if stopped else '최종 평가' if key=='gripdone' else '10 ms마다 접촉 확인'
        if 16.68<=t<16.83:box(x+18,135,'↓  3 N   ·   0.15초',gold)
        g=grip[j]
        bias=g['bias'][latest(g['t'],t)]
        msg='손 하나당 안쪽 목표 보정'
        val=f'{bias:.1f} mm'
        frac=bias/3
        if stopped:
            msg='양손 지지 상실'
            val='30 ms 지속'
            frac=1
        elif key=='gripdone':
            msg='최종 중심 오차'
            val='13.6 mm'
            color=gold
            frac=13.6/15
    else:
        head=('운반 보정 끔','운반 보정 켬')[j]
        idx=latest([r['ms'] for r in adj],t*1000)
        scale=adj[idx]['speed_scale'] if j else 1
        note=f'속도 배율   {scale*100:.0f}%'
        if 4.5<=t<4.7:box(x+18,135,'횡방향   8 N   ·   0.2초',gold)
        log=logs[j]
        peak=log['tray_deg'][:latest(log['t'],t)+1].max()
        msg='최대 트레이 기울기'
        val=f'{peak:.2f}°'
        frac=peak/10
        if key=='score':
            v=report[j]['settle_mm']
            note='정지 기준 통과' if v<=20 else '정지 기준 초과'
            color=mint if v<=20 else red
            val=f'{v:.1f} mm'
            frac=v/25
            msg='골반 수평 이동 폭'
    label(x+22,95,head,22,color)
    label(x+613,95,note,19,color,anchor='rm')
    label(x+22,567,msg,19,mid,limit=226)
    bar(x+261,567,195,6,frac,color)
    if key=='score':
        d.line((x+417,559,x+417,581),fill=ice,width=2)
    label(x+613,567,val,23,color,anchor='rm',limit=143)

summary=read('feedback/summary.json')
def endcard(k):
    label(66,77,'SteadyTray    /    MuJoCo',23,mint)
    label(66,154,'보정 전후, 같은 조건에서 몇 번 통과했나?',45)
    label(1212,158,'16조건  ·  총 32회',23,mid,anchor='rm')
    d.line((66,214,1213,214),fill=edge,width=2)
    for j,h in enumerate(['보정 끔','보정 켬']):
        label(437+405*j,256,h,21,[mid,mint][j])
    for r,(name,stage,extra) in enumerate([('물체 파지','grip',False),('운반  ·  보정값 조정','carry',False),('운반  ·  추가 시험','carry',True)]):
        y=328+r*86
        label(66,y,name,26)
        for j in range(2):
            x=437+j*405
            cases=[u['passed'] for u in summary if u['stage']==stage and u['active']==j and u.get('holdout',False)==extra]
            color=[mid,mint][j]
            bar(x,y-8,240,19,smooth((k-r*4)/20)*sum(cases)/len(cases),color)
            label(x+267,y,f'{sum(cases)} / {len(cases)}',27,color,'num')
    d.line((66,565,1213,565),fill=edge,width=2)
    label(66,614,'보정 후에도 파지 2건과 운반 1건은 실패했습니다.',26,gold)
    label(66,660,'접촉과 기울기는 시뮬레이터 내부값을 사용했습니다. 실기 성공률은 확인되지 않았습니다.',21,mid,'Medium')

def frame(i):
    global d
    c,k,t=seq[i]
    im=Image.new('RGB',(1280,720),bg)
    d=ImageDraw.Draw(im)
    if c.id=='end':
        endcard(k)
        return im
    if c.id=='start':
        photo=Image.open(images[i][0]).resize((1285,720),Image.Resampling.BICUBIC)
        mask=Image.fromarray(np.tile((255*(1-smooth((np.arange(1285)-560)/360))).astype('uint8'),(720,1)))
        im.paste(photo,(-95,0),mask)
        label(760,170,'SteadyTray    /    MuJoCo',24,mint)
        label(760,268,'돌발상황에',56)
        label(760,343,'대응하는 G1',56)
        d.rectangle((763,425,764+int(405*smooth(k/30)),428),fill=mint)
        label(760,490,'실시간 감시와 파지 재계획',29)
        label(760,544,'물체 교체부터 운반 중 흔들림까지',22,mid,'Medium')
        return im
    header(i,max(j for j,key in enumerate(sections) if first[key]<=i))
    if len(c.names)==1:
        im.paste(Image.open(images[i][0]),(0,74))
        caption=single(c,t)
    else:
        for j,path in enumerate(images[i]):
            im.paste(Image.open(path),(j*644,120))
            split(c,t,j)
        caption=split_text[c.id]
    footer(i,c,t,caption)
    return im

def encode():
    assert all(p.exists() for p in seen.values())
    chapters=raw/'chapters.txt'
    marks=['start']+sections+['end']
    lines=[';FFMETADATA1','title=SteadyTray | 돌발상황에 대응하는 G1']
    for m,stop,h in zip(marks,[first[n] for n in marks[1:]]+[len(seq)],['시작']+titles+['실험 결과']):
        lines.extend(['[CHAPTER]',f'TIMEBASE=1/{FPS}',f'START={first[m]}',f'END={stop}',f'title={h}'])
    chapters.write_text('\n'.join(lines)+'\n')
    music(raw/'music.wav',len(seq)/FPS,{n:i/FPS for n,i in first.items()})
    out=ROOT/'monitor.mp4'
    cmd=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
         '-r',str(FPS),'-i','-','-i',str(raw/'music.wav'),'-i',str(chapters),
         '-map','0:v','-map','1:a','-map_metadata','2','-map_chapters','2',
         '-c:v','libx264','-threads','6','-preset','fast','-crf','17','-pix_fmt','yuv420p',
         '-c:a','aac','-b:a','160k','-movflags','+faststart',str(out)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(len(seq)):
            proc.stdin.write(frame(i).tobytes())
            if not i%250:print(i,flush=True)
        proc.stdin.close()
        if proc.wait():raise RuntimeError('encoding failed')

if __name__=='__main__':
    if len(sys.argv)>2:
        for arg in sys.argv[2:]:
            i=int(arg)
            frame(i).save(raw/f'preview{i}.png')
    else:encode()
