"""Overlay response across 14 matched geometry pairs."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
d=Path(__file__).resolve().parent
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10,'axes.unicode_minus':False})
fig,axes=plt.subplots(3,1,figsize=(10,7.4),sharex=True)
fig.subplots_adjust(left=.16,bottom=.15,top=.80,right=.96,hspace=.23)
fig.text(.05,.93,'후진 중 정책 추론 지연에 따른 감속 정지',fontsize=19,fontweight='bold',color='#152c47')
fig.text(.05,.877,'MuJoCo  |  14개 배치씩  ·  선은 중앙값, 음영은 최솟값부터 최댓값까지의 범위',fontsize=11,color='#455971')
for folder,color,label in [('final_fault','#127569','추론 지연 30 ms'),('final_lag','#ab522c','추론 지연 100 ms + 명령 지연 4 ms')]:
    values=[]
    for path in (d/folder).rglob('*.npz'):
        with np.load(path) as f:
            a=f['log']
            assert int(f['status'])==39 and a[-1,62]==2605
            values.append([a[:-1,53],a[2605,1]-a[:-1,1],a[:-1,13]])
    v=np.array(values)
    assert len(v)==14
    x=a[:-1,0]-5.2
    for ax,y in zip(axes,v.transpose(1,0,2)):
        ax.plot(x,np.median(y,axis=0),color=color,lw=1.9,label=label)
        ax.fill_between(x,y.min(axis=0),y.max(axis=0),color=color,alpha=.14)
for ax,title in zip(axes,['속도 명령 (m/s)','전환 후 후진 거리 (mm)','병 기울기 (°)']):
    ax.set_ylabel(title)
    ax.axvline(.010,color='#485b70',ls='--',lw=1)
    ax.spines[:].set_visible(False)
    ax.grid(color='#e0e7ed')
    ax.set_xlim(-.2,3.6)
    ax.set_axisbelow(True)
axes[1].set_ylim(-28,100)
axes[0].legend(loc='lower right',frameon=False)
axes[-1].set_xlabel('지연을 넣은 정책 요청부터의 시간 (초)')
fig.text(.05,.038,'점선은 예비 정책으로 바뀐 시점(10 ms)이다. 속도 명령이 0이 된 뒤에도 로봇은 발을 딛고 균형을 잡는다.',color='#455971')
fig.savefig(d/'response.png',dpi=160)
