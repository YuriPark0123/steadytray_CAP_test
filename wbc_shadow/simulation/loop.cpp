#include <new>
#include "SimTorque.h"
#include <dds/dds.h>
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>

#include <unistd.h>
#include <ctime>
#include <cerrno>
using namespace std;

static int64_t ns(){
    timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}

// Explicit domain configuration: ignore external discovery settings and never
// publish on a robot interface or topic. The local reader drives the plant.
struct Transport {
    dds_entity_t domain=-1, writer=-1, reader=-1;
    bool init(){
        int id=168+getpid()%24;
        domain=dds_create_domain(id,
          "<CycloneDDS><Domain><General><Transport>none</Transport>"
          "<AllowMulticast>false</AllowMulticast></General>"
          "<Discovery><ParticipantIndex>none</ParticipantIndex></Discovery></Domain></CycloneDDS>");
        if(domain<0) return false;
        auto p=dds_create_participant(id,nullptr,nullptr);
        char name[64];
        snprintf(name,sizeof name,"SteadyTray_MuJoCo_%d",getpid());
        auto topic=dds_create_topic(p,&SimTorque_desc,name,nullptr,nullptr);
        auto qos=dds_create_qos();
        dds_qset_reliability(qos,DDS_RELIABILITY_BEST_EFFORT,0);
        dds_qset_history(qos,DDS_HISTORY_KEEP_LAST,1);
        reader=dds_create_reader(p,topic,qos,nullptr);
        writer=dds_create_writer(p,topic,qos,nullptr);
        dds_delete_qos(qos);
        return reader>=0 && writer>=0;
    }
    bool publish(const SimTorque &tx,SimTorque &rx){
        void* slot=&rx;
        dds_sample_info_t info{};
        return dds_write(writer,&tx)==DDS_RETCODE_OK &&
            dds_take(reader,&slot,&info,1,1)==1 && info.valid_data &&
            rx.tick==tx.tick && rx.issued_ns==tx.issued_ns &&
            memcmp(rx.torque,tx.torque,sizeof(tx.torque))==0;
    }
    ~Transport(){ if(domain>=0) dds_delete(domain); }
};
extern "C" int check_dds(){
    Transport bus;
    if(!bus.init()) return -1;
    SimTorque a{},b{};
    a.issued_ns=ns();
    return bus.publish(a,b)?1:0;
}
#include "qp.hpp"
#include "estimate.hpp"
#include "assist.hpp"
#include "sensing.hpp"
#include "desk/bridge.hpp"
#include <memory>

static void until(int64_t when){
    if(!getenv("STEADY_SIM_SPIN")){
    const auto wake=when-120000;
    timespec t{wake/1000000000,wake%1000000000};
    while(clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&t,nullptr)==EINTR){}
    }
    while(ns()<when){}
}

struct Channel {
    int rx,tx;
    double data[128]{};
    int last=-1, pending=-1;
    double stamp=0;
    explicit Channel(int *fds):rx(fds[0]),tx(fds[1]){}
    bool ask(int k,double* msg,int size){
        if(pending>=0) return false;
        pending=k;
        msg[0]=k; msg[1]=stamp=ns();
        return ::write(tx,msg,size*8)==size*8;
    }
    bool read(int count, double* trace){
        if(pending<0) return true;
        double result[128];
        auto n=::read(rx,result,(count+4)*8);
        if(n<0 && (errno==EAGAIN||errno==EINTR)) return true;
        double end=ns();
        if(n!=8*(count+4) || result[0]!=pending || result[1]!=stamp ||
            result[2]<stamp || result[3]<result[2] || end<result[3]) return false;
        for(int i=0;i<count+4;i++) if(!isfinite(result[i])) return false;
        copy_n(result+4,count,data);
        last=pending; pending=-1;
        // Enqueue, dispatch, completion and consumption on the same monotonic clock.
        copy_n(result+1,3,trace); trace[3]=end; trace[4]=last;
        data[127]=stamp;
        return true;
    }
};

// Compare attitude increments to body gyro over the last 50 ms before
// walking. A constant mounting offset is not observable with this check.
struct AttitudeCheck {
    double previous[4]{},rate[3]{},errors[25][3]{},sum[3]{};
    double step(int k,const mjData *state){
        const double *q=state->qpos+3,*w=state->qvel+3;
        if(k){
            double delta[3];
            mju_subQuat(delta,q,previous);
            auto &out=errors[(k-1)%25];
            for(int i=0;i<3;i++){
                sum[i]-=out[i];
                out[i]=delta[i]-.001*(w[i]+rate[i]);
                sum[i]+=out[i];
            }
        }
        copy_n(q,4,previous);
        copy_n(w,3,rate);
        return mju_norm3(sum)*180./M_PI;
    }
};

struct Guard {
    double x0=0,y0=0,dx=0,dy=0,rx=0,ry=0,z=0,handx=0,handy=0;
    int unloaded=0,air=0;
    bool clear=false;
    int observe(const Config &c, const mjModel *m,mjData *d,int k,bool back,double *a,bool lowering=false){
        auto T=d->xmat+9*c.tray, O=d->xmat+9*c.obj, P=d->xmat+9*c.pelvis;
        auto x=d->xpos+3*c.tray, y=d->xpos+3*c.obj, half=m->geom_size+3*c.plate;
        auto l=d->xpos+3*c.feet[0],r=d->xpos+3*c.feet[1];
        double rel[3],local[3],forces[3]{};
        int hits[2]={-1,-1},grip[2]{};
        for(int i=0;i<d->ncon;i++){
            auto g=d->contact[i].geom;
            for(int j=0;j<2;j++){
                int id=g[j],b=m->geom_bodyid[g[1-j]];
                if(id==c.floor_id || id==c.desk){
                    double f[6]; mj_contactForce(m,d,i,f);
                    if(id==c.floor_id){
                        for(int s=0;s<2;s++) if(b==c.feet[s]) forces[s]+=max(0.,f[0]);
                    }else if(b==c.tray) forces[2]+=max(0.,f[0]);
                    else if(m->geom_contype[g[1-j]]==2) return 21;
                }
                for(int s=0;s<2;s++) if(id==c.posts[s] && hits[s]!=b && grip[s]<2){
                    auto name=mj_id2name(m,mjOBJ_BODY,b);
                    if(name && !strncmp(name,s?"right_":"left_",s?6:5)){
                        hits[s]=b; grip[s]++;
                    }
                }
            }
        }
        mju_sub3(rel,y,x); mju_mulMatTVec3(local,T,rel);
        double bx=d->qpos[0]-.5*(l[0]+r[0]),by=d->qpos[1]-.5*(l[1]+r[1]);
        if(!k){
            dx=bx; dy=by; rx=local[0]; ry=local[1]; z=x[2];
            x0=d->qpos[0]; y0=d->qpos[1];
            if(min({forces[0],forces[1],forces[2]})<=0) return 22;
        }
        if(k==1300){ handx=d->qpos[0]; handy=d->qpos[1]; }
        double gap=x[2]-d->geom_xpos[3*c.desk+2]-m->geom_size[3*c.desk+2];
        for(int j=0;j<3;j++) gap-=abs(T[6+j])*half[j];
        auto tilt=[](double v){return acos(clamp(v,-1.,1.))*180/M_PI;};
        double roll=atan2(P[7],P[8])*180/M_PI;
        double vals[]={k*.002,(d->qpos[0]-x0)*1000,(d->qpos[1]-y0)*1000,(x[2]-z)*1000,
          gap*1000,roll,(bx-dx)*1000,(by-dy)*1000,forces[0],forces[1],forces[2],
          double(min(grip[0],grip[1])),tilt(T[8]),tilt(O[8]),hypot(local[0]-rx,local[1]-ry)*1000,
          d->ctrl[c.act[4]],d->ctrl[c.act[10]],ease((k-1300)/125.)};
        copy_n(vals,18,a);
        for(double value:vals) if(!isfinite(value)) return 23;
        if(a[11]<2 || a[12]>=10 || a[13]>=10 || a[14]>15 ||
            abs(local[0])>=half[0]-.03 || abs(local[1])>=half[1]-.03 ||
            abs(local[2]-half[2]-.065)>=.015) return 24;
        if(clear && !lowering && forces[2]>0) return 25;
        air=forces[2]==0?air+1:0;
        if(air>=20 || (air && gap>.001)) clear=true;
        if(!lowering && ((k>=1201 && k<=1300 && gap<.020) || (k>=1300 && gap<.010))) return 26;
        unloaded=min(forces[0],forces[1])<.1*max(1.,forces[0]+forces[1])?unloaded+1:0;
        if((!back || k<1925) && (abs(a[6])>40 || abs(a[7])>35 || abs(roll)>3 || unloaded>=20 ||
           (k>=1300 && max(abs(d->qpos[0]-handx),abs(d->qpos[1]-handy))>.05))) return 27;
        if(abs(a[6])>160 || abs(a[7])>160 || abs(roll)>15 || d->qpos[2]<.60 ||
           d->eq_active[c.weld]) return 28;
        for(int i=0;i<29;i++){
            double q=d->qpos[c.q[i]];
            if(!(q>=c.lo[i] && q<=c.hi[i])) return 29;
            if(!lowering && k==1300 && abs(d->qvel[c.v[i]])>.15) return 30;
        }
        return 0;
    }
};

extern "C" int first_torque(const Config *c, const mjModel* m,mjData* d,double* out){
    if(m->nv!=NV) return -1;
    WBC ctl(m,d,*c);
    return ctl.step(0,out)?0:1;
}

static bool valid(const Config &c,const double *goal){
    for(int j=0;j<29;j++){
        double center=(c.hi[j]+c.lo[j])/2;
        if(!(abs(goal[j]-center)<=(c.hi[j]-c.lo[j])*(j==14?.5:.85))) return false;
    }
    return true;
}

// Pins and scheduler policy are chosen by the caller. This is an isolated
// MuJoCo experiment. Every error ends the episode, never a hardware fallback.
extern "C" int run_loop_desk_v1(const Config *cfg,const mjModel *m,mjData *d,int *sockets,
                         int back,double authority,double *log,double *poses,int *completed,int mode,double *sensor,int recover,int command_lag,double fraction,const double *trace,double continuity,int fade,int backup,int reserve,int desk,double *record){
    const auto &c=*cfg;
    if(m->nv!=NV || m->nq!=72 || m->nu!=41 || abs(m->opt.timestep-.002)>1.e-9) return 1;
    unique_ptr<mjData,decltype(&mj_deleteData)> scratch(mode?mj_makeData(m):nullptr,mj_deleteData);
    if(mode && !scratch) return 33;
    mjData *state=mode?scratch.get():d;
    if(mode<0 || mode>6 || (mode==6 && !trace)) return 31;
    Sensing inputs{c,m,d,Estimate(m,scratch.get(),c),mode,trace};
    if(mode && !inputs.sample(0,sensor)) return 33;
    WBC ctl(m,state,c);
    if(fraction!=0 && (!mode || !inputs.e.both || !ctl.set_standing_pitch(fraction))) return 34;
    if(!(authority>=0 && authority<=1)) return 31;
    if(!(continuity>=0 && continuity<=1)) return 31;
    if(fade<0 || fade>2 || (fade && !(fraction>0 && mode==6))) return 31;
    if(backup && !(recover && back && mode && authority>0.)) return 31;
    ctl.reserve=reserve!=0;
    ctl.settle_before_walk=fade==2;
    const double initial_pitch=ctl.pitch_reference;
    if(desk && (mode!=6 || !recover || backup || back || !reserve || fade!=1 || authority!=.95 ||
                continuity!=.4 || fraction!=.65 || !record)) return 31;
    unique_ptr<DeskBridge> bridge(desk?new DeskBridge(ctl):nullptr);
    DeskPD pd[4]{};
    int contact=0;
    BalanceAssist assist(ctl,authority);
    double vx=0;
    Transport bus;
    SimTorque tx{},rx{};
    if(!bus.init() || !bus.publish(tx,rx)) return 2;
    Channel actor(sockets),ik(sockets+2),cam(sockets+4);
    Channel standby(backup?sockets+6:sockets);
    double spare_record[5]{};
    int verified=0,brake=-1;
    bool lost_standby=false;
    double initial_vx=0.;
    double msg[128]{},held[29]{};
    Guard monitor;
    AttitudeCheck attitude;
    auto picture=[&](int k){
        copy_n(d->site_xpos+3*c.site,3,msg+2); copy_n(d->site_xmat+9*c.site,9,msg+5);
        copy_n(d->xpos+3*c.obj,3,msg+14); copy_n(d->xmat+9*c.obj,9,msg+17);
        return cam.ask(k,msg,26);
    };
    double seed[5];
    for(int pass=0;pass<2;pass++){
        if(!picture(0)) return 3;
        for(int i=0;i<500 && cam.pending>=0;i++){
            if(!cam.read(8,seed)) return 3;
            if(cam.pending>=0) usleep(200);
        }
        if(cam.pending>=0) return 3;
    }
    if(command_lag<0 || command_lag>3) return 31;
    double delayed[4][29];
    for(auto &row:delayed) for(int j=0;j<29;j++) row[j]=d->ctrl[c.act[j]];
    // Preserve the last locally accepted effort. Never read back plant control
    // as an observation for ankle smoothing or actor history.
    double applied[29];
    copy_n(delayed[0],29,applied);
    int fault=0,reason=0;
    double qhold[29]{}, effort[29]{};
    if(mode==6){
        // Fault in private physics pages after fork before the first deadline.
        // Restore the identical initial integration state, including warmstart.
        unique_ptr<mjData,decltype(&mj_deleteData)> saved(mj_makeData(m),mj_deleteData);
        if(!saved) return 1;
        mj_copyData(saved.get(),m,d);
        mj_step(m,d);
        mj_copyData(d,m,saved.get());
    }
    int stop=desk?1924:(back?4425:2925);
    const int64_t t0=ns()+1000000;
    int gate=0,next_cam=1;
    const bool smooth=getenv("STEADY_SIM_FILTER")!=nullptr;
    const double walk_seconds=!backup?3.:(getenv("STEADY_SIM_WALK_32")?3.2:
                                       (getenv("STEADY_SIM_EXTEND_PLATEAU")?3.4:3.));
    int64_t last_request=0,first_request=0;
    double minz=1e6,maxz=-1e6;
    for(int k=0;k<=stop;k++){
        double *a=log+64*k;
        auto due=t0+2000000LL*k;
        until(due);
        a[18]=due; a[19]=ns();
        *completed=k+1;
        if(a[19]-due>=2000000) return 4;
        bool landing=desk && fault && bridge->reverse(k)<380;
        if(int err=monitor.observe(c,m,d,k,back,a,landing)) return err;
        if(desk){
            if(landing && a[10]>1. && abs(a[3])<=3.) contact++;
            else contact=0;
            a[63]=contact;
        }
        double *obs=sensor+17*k;
        // Use the same quintic ramp as the tray lift, before the policy gate.
        if(fade) ctl.pitch_reference=initial_pitch*(1.-ease((k-75)/800.));
        obs[13]=ctl.pitch_reference*180/M_PI;
        if(mode && k && !inputs.sample(k,obs)) return obs[12]>4?37:33;
        if(reserve && mode && (desk || k<1925)){
            obs[16]=attitude.step(k,state);
            if(!(obs[16]<=.6)) return 42;
        }
        if(mode && k>=1200 && k<=1300 && !inputs.e.both) return 34;
        if(k>=1201 && k<=1300){ minz=min(minz,a[3]); maxz=max(maxz,a[3]); }
        if(k%10==0) copy_n(d->qpos,72,poses+72*(k/10));
        if(!fault){
            if(!actor.read(62,a+24) || !ik.read(14,a+29) || !cam.read(8,a+34)) return 5;
            if(backup && brake<0){
                if(!standby.read(62,spare_record)) return 38;
                // Both workers see the identical request stream from tick zero.
                // Once a late primary is replaced, never drain it into control.
                if(actor.pending>=1930 && k-actor.pending>=5 &&
                   standby.last==actor.pending && verified>=5){
                    if(k-standby.last>10 || ns()-standby.data[127]>20000000 ||
                       !valid(c,standby.data)) return 38;
                    swap(actor,standby);
                    brake=k;
                    initial_vx=vx;
                    copy_n(spare_record,5,a+24);
                    a[27]=ns();
                }
                // Loss of redundancy also latches a stop. Do not discard a
                // healthy primary just because its standby missed a request.
                if(brake<0 && standby.pending>=1930 && k-standby.pending>=5 &&
                   actor.last==standby.pending && verified>=5){
                    if(k-actor.last>10 || ns()-actor.data[127]>20000000 ||
                       !valid(c,actor.data)) return 38;
                    brake=k;
                    initial_vx=vx;
                    lost_standby=true;
                }
                if(brake<0 && k%10==0 && k>0){
                    if(standby.pending>=0 || standby.last!=k-10) return 38;
                    if(actor.pending<0){
                        if(actor.last!=standby.last) return 38;
                        for(int i=0;i<62;i++)
                            if(abs(standby.data[i]-actor.data[i])>1.e-7) return 38;
                        verified++;
                    }
                }
            }
            a[62]=brake<0?0.:(lost_standby?-brake:brake);
            a[63]=verified;
            if(a[24]){
                a[39]=actor.data[58]; a[40]=actor.data[59];
                a[47]=actor.data[60]; a[48]=actor.data[61];
                a[41]=actor.data[4]; a[42]=actor.data[10];
                if(actor.last>=1250 && !valid(c,actor.data)) return 6;
                if(actor.last>=1250 && actor.last<1300){
                    if(actor.data[58]>10 || actor.data[59]!=1) return 7;
                    gate++;
                }
            }
            if(a[29]){
                // Once the lift has ended, suppress noisy wrist corrections at rest.
                double alpha=smooth && ik.last>=880 ? .2 : 1.;
                for(int j=0;j<14;j++)
                    ctl.goal[15+j]+=alpha*(ik.data[j]-ctl.goal[15+j]);
            }
            if(a[34]) a[43]=cam.data[7];
            a[44]=(ns()-cam.data[127])/1e6;
            int missed=a[44]>60?8:(k%10==0 && actor.pending>=0?13:0);
            if(missed && desk){
                fault=k; reason=missed;
            } else if(missed && recover && mode && k>=1300 && k<1925 && inputs.e.both && !assist.walking){
                // Simulated local hold only. No walking recovery, no automatic restart.
                if(k==1300 && (gate!=5 || maxz-minz>2 || !monitor.clear)) return 11;
                fault=k; reason=missed; stop=k+1000;
                ctl.anchor(true);
                for(int j=0;j<29;j++){
                    qhold[j]=state->qpos[c.q[j]];
                    effort[j]=applied[j];
                }
            } else if(a[44]>60) return 8;
        }
        if(desk){
            if(!inputs.e.both) return 34;
            // A rejected transfer never enters policy control. Lower under
            // the same WBC only while the original stance remains valid.
            if(!fault && k==1300 && (gate!=5 || maxz-minz>2 || !monitor.clear ||
                    (last_request-first_request)>129*25000000LL)){
                fault=k; reason=11;
            }
            if(fault){
                obs[11]=reason;
                if(bridge->fault>=0 && k>=fault+bridge->duration()){
                    bool stable=contact>=100 && abs(a[3])<=3;
                    for(int i=0;i<29;i++) if(!(abs(d->qvel[c.v[i]])<=.15)) stable=false;
                    double mean=0;
                    for(int i=0;i<100;i++) mean+=log[(k-i)*64+10]*.01;
                    if(stable && mean>=.75*1.342*9.81) return 43;
                    if(k==stop) return 44;
                }
            }else{
                if(k==stop) return 0;
                if(k*30>=next_cam*500){
                    if(cam.pending<0 && !picture(k)) return 9;
                    next_cam++;
                }
                if(k<1300 && k%10==0){
                    copy_n(state->qpos,72,msg+2);
                    copy_n(state->xmat+9*c.tray,9,msg+74);
                    if(!ik.ask(k,msg,83)) return 10;
                }
                if(k>=1300 && (actor.last<1290 || ns()-actor.data[127]>40000000)) return 16;
            }
            double *frame=record+211*k;
            memcpy(frame,&inputs.latest,sizeof(Sample));
            copy_n(ctl.goal,29,frame+94);
            if(!fault && k>=1300) for(int i=0;i<29;i++)
                frame[123+i]=c.pk[i]*(actor.data[i]-state->qpos[c.q[i]])-c.pd[i]*state->qvel[c.v[i]]+actor.data[29+i];
            copy_n(applied,29,frame+152);
            frame[210]=fault!=0;
            a[20]=ns();
            int status=bridge->step(k,fault,inputs.e.both,frame+94,frame+123,applied,tx.torque,a+59);
            a[21]=ns();
            if(status) return status;
            copy_n(tx.torque,29,frame+181);
            if(fault){
                stop=fault+bridge->duration()+350;
                if(stop>4425) return 31;
                a[62]=bridge->reverse(k);
            }
            if(!pd[k%4].encode(c,state,tx.torque)) return 45;
            if(!fault && k%10==0){
                msg[2]=0.;
                for(int i=0;i<29;i++){
                    msg[3+i]=state->qpos[c.q[i]]; msg[32+i]=state->qvel[c.v[i]];
                    msg[68+i]=k<1300?tx.torque[i]:applied[i];
                }
                copy_n(state->qpos+3,4,msg+61); copy_n(state->qvel+3,3,msg+65);
                copy_n(cam.data,7,msg+97);
                if(!actor.ask(k,msg,104)) return 14;
                a[45]=actor.stamp;
                if(!k) first_request=actor.stamp;
                else if(actor.stamp-last_request>40000000) return 15;
                last_request=actor.stamp;
            }
        }else if(fault){
            ctl.ankle_continuity=0.;
            obs[11]=reason;
            if(!inputs.e.both || abs(a[5])>3 || abs(a[6])>40 || abs(a[7])>35) return 35;
            if(k==stop) return 36;
            double prior[29];
            for(int j=0;j<29;j++) prior[j]=effort[j]+c.kp[j]*(qhold[j]-state->qpos[c.q[j]])
                                             -c.kd[j]*state->qvel[c.v[j]];
            if(!ctl.step(k,tx.torque,prior)) return 32;
        } else {
            if(k*30>=next_cam*500){
                if(cam.pending<0 && !picture(k)) return 9;
                next_cam++;
            }
            if(k<1300 && k%10==0){
                copy_n(state->qpos,72,msg+2); copy_n(state->xmat+9*c.tray,9,msg+74);
                if(!ik.ask(k,msg,83)) return 10;
            }
            if(k==1300 && (gate!=5 || maxz-minz>2 || !monitor.clear ||
                  (last_request-first_request)>129*25000000LL)) return 11;
            if(k==stop){
                if(brake<0) return 0;
                if(vx!=0. || assist.walking || assist.restored<0 || k-assist.restored<250 ||
                   !inputs.e.both || hypot(state->qvel[0],state->qvel[1])>.05) return 40;
                return 39;
            }
            a[20]=ns();
            if(k<1300){
                if(!ctl.step(k,tx.torque)) return 12;
                if(k==1299) copy_n(tx.torque,29,held);
            }
            a[21]=ns();
            if(k%10==0){
                if(actor.pending>=0) return 13;
                double t=(k-1925)*.002;
                // Limit speed and lengthen ramps in the redundant walking experiment.
                const double speed=backup?.27:.30;
                double ramp=backup?.8:(smooth?.7:.5);
                msg[2]=back?-speed*ease(t/ramp)*ease((walk_seconds-t)/ramp):0.;
                if(brake>=0){
                    // Only decrease speed. A late decision in the original
                    // deceleration must never lengthen the planned motion.
                    double ramped=initial_vx*(1.-ease((k-brake)*.002/ramp));
                    msg[2]=max(ramped,msg[2]);
                    if(msg[2]>0. || abs(msg[2])>abs(vx)+1.e-10) return 40;
                }
                vx=a[49]=msg[2];
                for(int i=0;i<29;i++){
                    msg[3+i]=state->qpos[c.q[i]]; msg[32+i]=state->qvel[c.v[i]];
                    msg[68+i]=k<1300?tx.torque[i]:applied[i];
                }
                copy_n(state->qpos+3,4,msg+61); copy_n(state->qvel+3,3,msg+65);
                copy_n(cam.data,7,msg+97);
                if(!actor.ask(k,msg,104)) return 14;
                if(backup && brake<0 && !standby.ask(k,msg,104)) return 38;
                a[45]=actor.stamp;
                if(k==0) first_request=actor.stamp;
                else if(actor.stamp-last_request>40000000) return 15;
                last_request=actor.stamp;
            }
            if(k>=1300){
                if(mode && fraction>0 && k<1925 && !inputs.e.both) return 34;
                if(!ctl.track_ankles(k,continuity,applied)) return 31;
                obs[14]=applied[4];
                obs[15]=applied[10];
                if(actor.last<1290 || ns()-actor.data[127]>40000000) return 16;
                for(int i=0;i<29;i++){
                    double u=c.pk[i]*(actor.data[i]-state->qpos[c.q[i]])-c.pd[i]*state->qvel[c.v[i]]+actor.data[29+i];
                    tx.torque[i]=(1-a[17])*held[i]+a[17]*u;
                }
                if(authority>0. && !assist.step(k,vx,tx.torque,a,mode?&inputs.e:nullptr)) return 32;
            }
        }
        for(int i=0;i<29;i++) if(!(abs(tx.torque[i])<=c.limit[i]+1e-6)) return 17;
        if(reserve && k>=1300 && k<1925){
            // Never let reallocation conceal excessive unmodified demand.
            // End this simulation before publishing a rejected transition.
            if(max(abs(a[59]),abs(a[60]))>=WBC::budget ||
               max(abs(tx.torque[4]),abs(tx.torque[10]))>=WBC::budget-1.e-6) return 41;
        }
        tx.tick=k; tx.issued_ns=ns();
        a[22]=tx.issued_ns;
        if(!bus.publish(tx,rx)) return 18;
        a[23]=ns();
        copy_n(rx.torque,29,delayed[k%4]);
        copy_n(delayed[(k+4-command_lag)%4],29,applied);
        for(int i=0;i<29;i++){
            double u=desk && k>=command_lag?pd[(k+4-command_lag)%4].effort(c,i,d):applied[i];
            if(desk && (!(abs(u)<=c.limit[i]) || ((i==4 || i==10) && abs(u)>=WBC::budget))) return 46;
            d->ctrl[c.act[i]]=u;
        }
        mj_step(m,d);
        a[46]=ns();
        if(a[23]-a[18]>=2000000) return 19;
    }
    return 0;
}

// Replay the reference Python controller's wrist targets only in the numerical
// equivalence test. The real-time loop does not call back into Python.
extern "C" int compare_step(const Config *cfg,const mjModel* m,mjData *d,int k,
                            double *memory,const double *goal,double *tau){
    if(m->nv!=NV || k<0) return -1;
    WBC *w=reinterpret_cast<WBC*>(memory);
    static_assert(sizeof(WBC)<=8192);
    static_assert(alignof(WBC)<=alignof(double));
    if(k==0) w=new (memory) WBC(m,d,*cfg);
    copy_n(goal,29,w->goal);
    return w->step(k,tau)?0:1;
}
