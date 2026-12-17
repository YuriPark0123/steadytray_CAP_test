from pathlib import Path
import json, numpy as np
BASE=Path(__file__).resolve().parent
FPS=30
class Run:
    def __init__(self,run):
        self.path=BASE/run
        r=self.r=json.loads((self.path/'report.json').read_text())
        assert r['success']
        self.s=dict(np.load(self.path/'states.npz',allow_pickle=False))
        self.n=round(r['wall']*FPS)
        self.t=np.arange(1,self.n+1)*r['wall']/self.n
        self.idx=np.clip(np.searchsorted(self.s['wall'],self.t,side='right')-1,0,len(self.s['wall'])-1)
        self.ev=lambda name:[e for e in r['trace'] if e['fn']==name]
        self.at=lambda name,i=0:self.ev(name)[i]['wall']
        self.bridge=r['program']['orchestration']['bridge']['events']
        waits={e['args']:e for e in self.ev('inference_clock')}
        self.plan,self.prep=waits['planning'],waits['preparation']
        self.recovery=waits.get('recovery')
        self.dec=next(x for x in r['program']['orchestration']['decisions'] if x['model_call'] and x['source']=='measured_contract')
        self.cap=self.at('select_policy')
        self.search=self.at('view_search') if self.ev('view_search') else None
        self.found=self.at('view_recovered') if self.search else self.at('go_ready')
        self.close=self.at('set_hand',1)-.7
        self.grab=self.at('grasp_support')
        self.rise=self.at('verify_lift')
        self.over=next(e['wall'] for e in self.ev('walk') if e['wall']>self.rise)
        self.lower=self.at('lower_until_contact')
        self.release=self.at('release_object')
        self.place=self.at('place_can')
        self.answer=self.prep['wall']
        self.align=next(e['sim_s'] for e in self.bridge if e.get('action')=='grasp_handles')
        self.grip=self.at('grasp_handles')
        self.policy=self.at('policy_handoff')
        self.walk=self.at('lift_tray')
        self.stop=self.at('carry_walk')-.5
        self.chap=[(0,'계획'),(self.cap,'캔 집기'),(self.rise,'트레이에 놓기'),(self.place,'인수 조건 추론'),
                   (self.answer,'자세 보정'),(self.align,'손잡이 파지'),(self.policy,'전신 전환'),(self.walk,'후진 · 정지')]
        if self.search: self.chap[1:2]=[(self.cap,'캔 찾기'),(self.found,'캔 집기')]

        if self.recovery:
            self.fault=self.at('monitor_fault')
            self.resume=self.at('recovery_complete')
            self.found=self.resume
            self.chap=[(a,b) for a,b in self.chap if b!='캔 집기']
            self.chap.extend([(self.fault,'복구 추론'),(self.recovery['wall'],'옆걸음'),(self.resume,'캔 집기')])
            self.chap.sort()
