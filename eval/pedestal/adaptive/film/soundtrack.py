"""Original soft keys and cue tones. No recorded robot audio."""
import wave
import numpy as np

def music(path,length,starts):
    hz=48000
    buf=np.zeros((round(hz*length),2))
    def note(when,key,duration,level,pan=0,attack=.02):
        start=round(when*hz)
        part=buf[start:start+round(hz*duration)]
        t=np.arange(len(part))/hz
        w=2*np.pi*440*(2**((key-69)/12))*t
        a=np.minimum(t/attack,1)*np.exp(-3.6*t/duration)*np.minimum((duration-t)/.25,1)
        tone=np.sin(w)+.15*np.sin(2.002*w)+.08*np.cos(3*w)*np.exp(-9*t)
        part+=level*(tone*a)[:,None]*np.sqrt([1-pan,1+pan])
    chords=[[38,57,64,66,69],[33,57,61,64,71],[35,54,62,66,69],[31,55,59,62,69]]
    for i,start in enumerate(np.arange(0,length-2,3.2)):
        chord=chords[i%4]
        note(start,chord[0],4.9,.089,attack=.12)
        for j in range(1,5):
            note(start+.045*j,chord[j],5.7,.029,.17*(j-2),.48)
        if start<100:
            for tick,j in [(0,1),(3,3),(5,4),(7,2)][:3+i%2]:
                note(start+tick*.4,chord[j]+(12 if tick==5 else 0),1.9,.037,(-1)**tick*.29)
    for name,delta in [('switch',3),('thumb',0),('pull',1.8),('brake',0)]:
        note(starts[name]+delta,74,.7,.069)
        note(starts[name]+delta+.16,69,.62,.058)
    for name in ('reach','walk','alt','save','end'):
        for j,key in enumerate([69,76,78]):
            note(starts[name]+.16*j,key,1.55,.049,.23*(j-1))
    buf[-hz*3:]*=np.linspace(1,0,hz*3)[:,None]
    with wave.open(str(path),'wb') as out:
        out.setparams((2,2,hz,0,'NONE',''))
        out.writeframes((buf*30000).astype('<i2').tobytes())
