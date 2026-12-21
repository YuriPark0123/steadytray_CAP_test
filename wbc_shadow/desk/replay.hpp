// File-only timing harness. Output contains errors and timings, no commands.
#include <chrono>
#include <ctime>
#include <cstdint>
#include <thread>
#include "bridge.hpp"

// ctypes releases the GIL here so the policy thread can run during the wait.
// Python time.monotonic_ns() uses CLOCK_MONOTONIC on the Linux target.
extern "C" int desk_wait_until(int64_t deadline){
    for(;;){
        timespec now{};
        if(clock_gettime(CLOCK_MONOTONIC,&now)) return -1;
        const int64_t ns=now.tv_sec*1000000000LL+now.tv_nsec;
        if(deadline<=ns) return 0;
        if(deadline-ns>50000000LL) return -1;
    }
}

extern "C" int replay_desk(Observer *o,const double *rows,int count,double height,
                           int realtime,double *times){
    using namespace std::chrono;
    if(!o || !rows || !times || count<1 || count>4425 || !(height>=.02 && height<=.15)
          || o->e.started || o->w) return 50;
    o->c.height=height;
    optional<DeskBridge> bridge;
    auto start=steady_clock::now()+milliseconds(10);
    for(int k=0;k<count;k++){
        auto due=start+microseconds(k*2000LL);
        if(realtime){
            if(realtime==1) std::this_thread::sleep_until(due-microseconds(120));
            while(steady_clock::now()<due){}
        }
        auto begin=steady_clock::now();
        const double *x=rows+211*k;
        for(int i=0;i<211;i++) if(!isfinite(x[i])) return 51;
        if(x[210]!=0 && x[210]!=1) return 51;
        Sample s;
        memcpy(&s,x,sizeof s);
        if(!o->e.update(s,.002) || !o->e.both) return 52;
        if(!k){
            o->w.emplace(o->e.m,o->d,o->c);
            o->w->reserve=true;
            if(!o->w->set_standing_pitch(.65)) return 53;
            bridge.emplace(*o->w);
        }
        double out[29],diag[3]{};
        int code=bridge->step(k,x[210]!=0,o->e.both,x+94,x+123,x+152,out,diag);
        if(code) return code;
        DeskPD pd{};
        if(!pd.encode(o->c,o->d,out)) return 45;
        double err=0;
        for(int i=0;i<29;i++){
            double v=pd.effort(o->c,i,o->d);
            if(!isfinite(v)) return 54;
            err=max(err,abs(v-x[181+i]));
        }
        auto end=steady_clock::now();
        times[k*3]=realtime?duration<double,micro>(begin-due).count():0.;
        times[k*3+1]=duration<double,micro>(end-begin).count();
        times[k*3+2]=err;
    }
    if(bridge->fault<1 || bridge->fault+bridge->duration()>count || count>bridge->fault+bridge->duration()+350) return 55;
    return 0;
}
