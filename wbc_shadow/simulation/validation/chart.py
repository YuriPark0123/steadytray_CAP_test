"""Four variants of the identical field-driven handoff. One dot per geometry."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
root=Path(__file__).resolve().parent
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10,'axes.unicode_minus':False})
rows=list(csv.DictReader((root/'results.csv').open()))
labels=['기존 WBC','고정 보정','점진 해제','추가 감쇠']
colors=['#63758b','#4875ac','#06766e','#b96625']
fig,axes=plt.subplots(2,2,figsize=(11.6,6.6))
fig.subplots_adjust(left=.105,bottom=.13,top=.81,right=.96,wspace=.35,hspace=.54)
fig.text(.04,.916,'발목 명령 변화와 병 기울기를 함께 비교한 결과',fontsize=19,fontweight='bold',color='#152c47')
fig.text(.04,.866,'MuJoCo  |  14개 파지 배치  ·  같은 수신 간격과 초기 골반 기울기 2.28°  ·  추가 명령 지연 없음',fontsize=11,color='#455971')
for ax,(key,title) in zip(axes.flat,[('blend_step','인계 중 2 ms당 최대 발목 명령 변화 (Nm)'),('peak_ankle_Nm','전체 구간 발목 명령 토크 최댓값 (Nm)'),('forward_pre_mm','인계 시작부터 후진 직전까지 최대 전진 (mm)'),('peak_bottle_deg','전체 구간 최대 병 기울기 (°)')]):
    for i,name in enumerate(['base','fixed','fade','settle']):
        x=np.array([float(r[key]) for r in rows if r['variant']==name and r['status']=='complete'])
        assert len(x)==14
        ax.scatter(x,i+np.linspace(-.15,.15,len(x))[np.argsort(np.argsort(x))],s=20,color=colors[i],alpha=.50,linewidths=0)
        ax.plot([x.mean()]*2,[i-.27,i+.27],color=colors[i],lw=3)
        ax.annotate(f'{x.max():.2f}',(x.max(),i),xytext=(6,0),textcoords='offset points',va='center',color=colors[i],fontsize=10)
    ax.set_ylim(3.5,-.5)
    ax.set_yticks(range(4),labels)
    ax.set_title(title,loc='left',pad=10,fontweight='bold',color='#152c47')
    ax.set_xlim(*{'blend_step':(0,6.7),'peak_ankle_Nm':(17.9,20.15),'forward_pre_mm':(0,2.4),'peak_bottle_deg':(0,10.6)}[key])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,colors='#384f67')
    ax.grid(axis='x',color='#e0e7ed')
fig.text(.04,.034,'점은 각 배치의 최댓값, 세로선은 14개 배치 평균, 오른쪽 숫자는 가장 큰 값이다. 모두 모의 시험 결과다.',color='#455971')
fig.savefig(root/'comparison.png',dpi=165)
