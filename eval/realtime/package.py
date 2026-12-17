"""Attach chapters without retiming or recompressing any frame."""
from timeline import Run,FPS,BASE
from pathlib import Path
import json,sys,subprocess,cv2,os,imageio_ffmpeg,html
x=Run(sys.argv[1]);p=x.path
chapters=x.chap
duration=x.n/FPS
ff=imageio_ffmpeg.get_ffmpeg_exe()
meta=';FFMETADATA1\ntitle=SteadyTray · G1 · 실시간 전체 실행\n'
links=''
for i,(t,name) in enumerate(chapters):
    end=chapters[i+1][0] if i+1<len(chapters) else duration
    meta+=f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(1000*t)}\nEND={round(1000*end)}\ntitle={name}\n'
    links+=f'<button data-at="{t:.3f}"><span>{int(t)//60:02}:{int(t)%60:02}</span> {html.escape(name)}</button>'
(p/'chapters.txt').write_text(meta)
dest=p if x.r.get('walks') else BASE
movie=dest/'SteadyTray_G1_1x.mp4'
subprocess.run([ff,'-loglevel','error','-y','-i',str(p/'SteadyTray_realtime.mp4'),'-i',str(p/'chapters.txt'),
    '-map','0:v:0','-map_metadata','1','-map_chapters','1','-c:v','copy','-movflags','+faststart',str(movie)],check=True)
subprocess.run([ff,'-loglevel','error','-xerror','-threads','5','-i',str(movie),'-f','null','-'],check=True)
video=cv2.VideoCapture(str(movie))
assert video.isOpened() and video.get(7)==x.n and video.get(5)==FPS and video.get(3)==1920 and video.get(4)==1080
assert abs(duration-x.r['wall'])<1/FPS
for i in [0,round(x.close*FPS),round(x.answer*FPS),x.n-1]:
    video.set(1,i)
    ok,f=video.read()
    assert ok
    if i==round(x.close*FPS): cv2.imwrite(str(dest/'poster.jpg'),cv2.resize(f,(1280,720),interpolation=cv2.INTER_AREA))
video.release()
print('verified',movie,movie.stat().st_size,x.n,FPS,duration)
page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SteadyTray · 실시간 전체 실행</title>
<style>
body{margin:22px auto;padding:0 3vw;max-width:1320px;background:#0b141e;color:#f1f6fa;font:16px/1.6 system-ui,sans-serif;word-break:keep-all}
h1{font-size:clamp(20px,2.6vw,32px);margin:6px 0 14px}video{width:100%;max-height:73vh;display:block;background:black}nav{display:flex;gap:6px;flex-wrap:wrap;margin:16px 0}
a,span{color:#60e6be}button{font:inherit;font-size:15px;background:#142435;color:#f1f6fa;border:1px solid #33475c;padding:7px 10px;border-radius:6px;cursor:pointer}
button:hover,button[aria-current=true]{border-color:#60e6be}p{color:#b7c7d5}strong{color:#fff}header{display:flex;align-items:baseline;justify-content:space-between;gap:10px}
</style><header><h1>SteadyTray · G1 실시간 실행</h1><a href="SteadyTray_G1_1x.mp4" download>MP4 저장</a></header>
<video id="movie" controls playsinline preload="metadata" poster="poster.jpg" src="SteadyTray_G1_1x.mp4"></video><nav>''' + links + '''</nav>
<p>화면 상단은 실제 경과 시간과 MuJoCo 물리 시간입니다. 오른쪽은 제어기에 도착한 모의 RGB-D 프레임입니다. <strong>탐지</strong>는 태그 검출 계산 시간이고, <strong>촬영 후</strong>는 해당 프레임이 촬영된 뒤 흐른 시간입니다. 회색 표시는 태그 미검출을 뜻합니다.</p>
<p>이 영상은 실시간으로 진행한 시뮬레이션의 기록입니다. 카메라 전달 지연의 하한은 30 ms로 설정했고 CaP 단계의 이동은 장면의 상대 위치를 변경했습니다. 실물 통신과 구동기의 지연은 포함하지 않았습니다. <a href="search/timing.json">시간 측정값</a> · <a href="search/report.json">전체 로그</a></p>
<script>const v=document.querySelector("video"),bs=[...document.querySelectorAll("button")];for(const b of bs)b.onclick=()=>{v.currentTime=Number(b.dataset.at);v.play()};v.ontimeupdate=()=>{for(const [i,b] of bs.entries())b.setAttribute("aria-current",String(v.currentTime>=Number(b.dataset.at)&&(!bs[i+1]||v.currentTime<Number(bs[i+1].dataset.at))))}</script></html>'''
if x.r.get('walks'):
    page=page.replace("search/","").replace("CaP 단계의 이동은 장면의 상대 위치를 변경했습니다.","CaP 구간은 양발 접촉과 관절 토크로 보행합니다. 이동 구간의 외부 카메라는 고정했습니다.")
(dest/'index.html').write_text(page)
