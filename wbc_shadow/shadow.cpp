// Standalone read-only diagnostics. No SDK, transport or simulator step.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <mujoco/mujoco.h>
using namespace std;
#include "qp.hpp"
#include "estimate.hpp"

struct Observer {
    Config c{};
    mjData *d;
    Estimate e;
    optional<WBC> w;
    bool loaded=false,reserve=false;
    double fraction=0.;
    Observer(const mjModel *model,mjData *data,const Config &cfg):
        c(cfg),d(data),e(model,data,c){}
};

extern "C" Observer *create(const mjModel *m,mjData *d,const void *blob,size_t length){
    if(!m || !d || m->nv!=NV || m->nq!=72 || length!=sizeof(Config)) return nullptr;
    Config c;
    memcpy(&c,blob,sizeof(c));
    for(int j=0;j<29;j++){
        if(c.q[j]!=7+j+(j>=22?11:0) || c.v[j]!=c.q[j]-1 || !(c.limit[j]>0)) return nullptr;
    }
    for(int b:{c.pelvis,c.tray,c.obj,c.feet[0],c.feet[1],c.hands[0],c.hands[1]})
        if(b<=0 || b>=m->nbody) return nullptr;
    return new Observer(m,d,c);
}
extern "C" void destroy(Observer *o){delete o;}

static int project(Observer *o,const double *data,double dt,double *out,const double *prior){
    Sample sample;
    if(data) memcpy(&sample,data,sizeof sample);
    auto &e=o->e;
    auto d=o->d;
    auto &c=o->c;
    // Re-evaluate a changed PD proposal without integrating the same
    // LowState twice. Only reproject_packet can request this path.
    if(data ? !e.update(sample,dt) : (!prior || !o->w || !e.both)) return 1;
    copy_n(e.f,2,out);
    out[2]=e.spread;
    out[3]=e.both;
    copy_n(d->qpos,3,out+4);
    copy_n(d->subtree_com+3*c.pelvis,3,out+7);
    for(int i=0;i<2;i++){
        double mid=.5*(d->xpos[3*c.feet[0]+i]+d->xpos[3*c.feet[1]+i]);
        out[10+i]=d->qpos[i]-mid;
    }
    if(!e.both){
        o->w.reset();
        return 2;
    }
    if(!o->w){
        o->w.emplace(e.m,d,c);
        o->w->anchor(true);
        if(!o->w->set_standing_pitch(o->fraction)) return 1;
    }
    // Snapshot projection, no 500 Hz derivative across sparse field samples.
    o->w->fresh=true;
    o->w->reserve=o->reserve && prior;
    if(!o->w->step(o->loaded?1300:0,out+12,prior?prior:sample.tau)) return 3;
    for(int i=0;i<29;i++) if(!(abs(out[12+i])<=c.limit[i]+1e-6)) return 4;
    return 0;
}
extern "C" void set_loaded(Observer *o,int enabled){o->loaded=enabled!=0;}
extern "C" int set_posture(Observer *o,double fraction){
    if(o->w || !(fraction>=0 && fraction<=1)) return 0;
    o->fraction=fraction;
    return 1;
}

extern "C" int observe(Observer *o,const double *data,double dt,double *out){
    return project(o,data,dt,out,nullptr);
}

// Evaluate a recorded PD proposal at measured state. There is no previous
// 2 ms command in sparse logs, so do not invent an ankle continuity reference.
extern "C" int observe_packet(Observer *o,const double *data,double dt,double *out,const double *pd){
    double prior[29];
    for(int i=0;i<29;i++){
        const double *p=pd+5*i;
        if(!(p[2]>=0. && p[3]>=0.)) return 1;
        prior[i]=p[2]*(p[0]-data[i])+p[3]*(p[1]-data[29+i])+p[4];
        if(!isfinite(prior[i])) return 1;
    }
    return project(o,data,dt,out,prior);
}

extern "C" int reproject_packet(Observer *o,const double *prior,double *out){
    for(int i=0;i<29;i++) if(!isfinite(prior[i])) return 1;
    return project(o,nullptr,0.,out,prior);
}

extern "C" void set_reserve(Observer *o,int enabled){ o->reserve=enabled!=0; }
extern "C" double ankle_budget(){ return WBC::budget; }

#ifdef DESK_REPLAY
#include "desk/replay.hpp"
#endif
