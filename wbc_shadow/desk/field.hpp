// Stationary, near handles, 1.342 kg only. No DDS here. The single publisher
// passes a coherent sample and receives a checked 29 x (q,dq,kp,kd,tau).
#include "bridge.hpp"
#include <memory>

struct Field {
    Observer &o;
    const mjModel *m;
    mjData *d;
    unique_ptr<mjData,decltype(&mj_deleteData)> ik;
    optional<DeskBridge> bridge;
    double pos[2][3]{}, rot[2][9]{}, origin[3]{}, axes[9]{}, q0[29]{}, base[3]{};
    double last[29]{}, goal[29]{}, zmin=1., zmax=-1.;
    int tick=0, error=0, gate=0;
    bool holding=false;

    explicit Field(Observer &obs):o(obs),m(obs.e.m),d(obs.d),ik(mj_makeData(m),mj_deleteData){}

    // Same damped, arm-only Jacobian solve as the simulation wrist worker.
    // Use a separate data arena; never write IK predictions to LowState.
    bool wrists(double z,double alpha){
        auto &c=o.c;
        double axis[3],v[3],q[4],R[9],target[2][3],T[2][9];
        for(int j=0;j<3;j++){
            axis[j]=0.;
            for(int l=0;l<3;l++) axis[j]+=d->xmat[9*c.tray+3*j+l]*axes[6+l];
        }
        v[0]=clamp(.5*axis[1],-.06,.06);
        v[1]=clamp(-.5*axis[0],-.06,.06);
        v[2]=0.;
        double angle=mju_normalize3(v);
        mju_axisAngle2Quat(q,v,angle);
        mju_quat2Mat(R,q);
        auto a=ik.get();
        copy_n(d->qpos,72,a->qpos);
        for(int s=0;s<2;s++){
            double delta[3];
            mju_sub3(delta,pos[s],origin);
            mju_mulMatVec3(target[s],R,delta);
            mju_addTo3(target[s],origin);
            target[s][2]+=z;
            mju_mulMatMat(T[s],R,rot[s],3,3,3);
        }
        double worst=0.;
        for(int iter=0;iter<12;iter++){
            mj_kinematics(m,a);
            mj_comPos(m,a);
            worst=0.;
            for(int s=0;s<2;s++){
                int body=c.hands[s],start=15+7*s;
                double e[6],D[9],jac[6][NV],A[36]{},sol[6];
                mju_sub3(e,target[s],a->xpos+3*body);
                mju_mulMatMatT(D,T[s],a->xmat+9*body,3,3,3);
                rotvec(e+3,D);
                double err=mju_norm3(e)+.05*mju_norm3(e+3);
                if(!isfinite(err)) return false;
                worst=max(worst,err);
                mj_jacBody(m,a,jac[0],jac[3],body);
                for(int i=0;i<6;i++) for(int j=0;j<6;j++){
                    for(int l=start;l<start+7;l++)
                        A[6*i+j]+=jac[i][c.v[l]]*jac[j][c.v[l]];
                    if(i==j) A[6*i+j]+=1.e-4;
                }
                if(mju_cholFactor(A,6,1.e-12)!=6) return false;
                mju_cholSolve(sol,A,e,6);
                for(int l=start;l<start+7;l++){
                    double du=0.;
                    for(int j=0;j<6;j++) du+=jac[j][c.v[l]]*sol[j];
                    auto &p=a->qpos[c.q[l]];
                    p=clamp(p+clamp(du,-.2,.2),c.lo[l],c.hi[l]);
                }
            }
            if(worst<.001) break;
        }
        if(worst>.012) return false;
        for(int j=15;j<29;j++){
            double p=a->qpos[c.q[j]];
            if(!(abs(p-q0[j])<.8)) return false;
            goal[j]+=alpha*(p-goal[j]);
        }
        return true;
    }

    static bool safe(const Config &c,int i,double u){
        return abs(u)<=c.limit[i] && ((i!=4 && i!=10) || abs(u)<WBC::budget-1.e-6);
    }

    int step(const double *x,double dt,const double *hold,const double *target,
             const double *gravity,int trip,int policy_frame,double *pd,double *diag){
        auto &c=o.c;
        Sample sample;
        memcpy(&sample,x,sizeof sample);
        for(int i=0;i<94;i++) if(!isfinite(x[i])) return 51;
        if(!(dt>=0 && dt<=.010) || (!tick && !dt) ||
           (dt && !o.e.update(sample,dt)) || !o.e.both) return 52;
        if(!tick){
            if(trip || !ik) return 35;
            c.height=.060;
            copy_n(d->xpos+3*c.tray,3,origin);
            copy_n(d->xmat+9*c.tray,9,axes);
            copy_n(d->qpos,3,base);
            for(int s=0;s<2;s++){
                copy_n(d->xpos+3*c.hands[s],3,pos[s]);
                copy_n(d->xmat+9*c.hands[s],9,rot[s]);
            }
            for(int j=0;j<29;j++){
                q0[j]=goal[j]=sample.q[j];
                const double *p=hold+5*j;
                for(int l=0;l<5;l++) if(!isfinite(p[l])) return 53;
                if(!(p[2]>0 && p[3]>=0)) return 53;
                last[j]=p[2]*(p[0]-sample.q[j])+p[3]*(p[1]-sample.dq[j])+p[4];
                if(!safe(c,j,last[j])) return 53;
            }
            for(double dz:{.020,.040,.060}) if(!wrists(dz,0.)) return 54;
            o.w.emplace(m,d,c);
            o.w->anchor(true);
            o.w->reserve=true;
            if(!o.w->set_standing_pitch(.65)) return 55;
            bridge.emplace(*o.w);
        }
        const int k=tick;
        const double z=d->xpos[3*c.tray+2]-origin[2];
        diag[0]=z;
        diag[1]=d->qpos[0]-base[0];
        diag[2]=d->qpos[1]-base[1];
        diag[3]=min(o.e.f[0],o.e.f[1]);
        double R[9];
        mju_mulMatMatT(R,d->xmat+9*c.tray,axes,3,3,3);
        if(!(abs(diag[1])<=.040 && abs(diag[2])<=.035 && R[8]>cos(10.*M_PI/180.)
             && z>=-.015 && z<=.105 && d->xmat[9*c.pelvis+8]>cos(8.*M_PI/180.))) return 56;
        for(int i:{4,10}) if(abs(sample.tau[i])>=WBC::budget) return 57;
        if(k>=1201 && k<=1300){ zmin=min(zmin,z); zmax=max(zmax,z); }
        if(!trip && bridge->fault<0 && k<1300 && k%10==0 &&
           !wrists(c.height*ease((k*.002-.15)/1.6),k>=880?.2:1.)) trip=54;
        double actor[29]{},out[29]{},info[3]{};
        if(!trip && bridge->fault<0){
            bool ok=true;
            for(int j=0;j<29;j++){
                if(!isfinite(target[j]) || !isfinite(gravity[j])) return 58;
                actor[j]=c.pk[j]*(target[j]-sample.q[j])-c.pd[j]*sample.dq[j]+gravity[j];
                if(!isfinite(actor[j])) return 58;
                if(k>=1250 && k<=1300 && policy_frame){
                    double required=sample.q[j]+(last[j]+c.pd[j]*sample.dq[j]-gravity[j])/c.pk[j];
                    if(!(required>=c.lo[j] && required<=c.hi[j] && abs(sample.dq[j])<=.15)) ok=false;
                    if((j==1 || j==7) && abs(actor[j]-last[j])>10.) ok=false;
                }
            }
            if(k>=1250 && k<=1300 && policy_frame) gate=ok?gate+1:0;
            if(k==1300 && (gate<5 || zmax-zmin>.002 || z<.040 || z>.090)) trip=11;
            // Fixed stationary test. Deliberately return before the simulation
            // horizon; never continue to a walking policy or repeat the lift.
            if(k>=1900) trip=60;
        }
        if(trip && bridge->fault<0) diag[4]=trip;
        if(bridge->fault>=0 && k>=bridge->fault+bridge->duration()){
            // No desk force sensor. Keep regulating at the original height.
            // Never infer contact or authorize finger opening from wrist height.
            holding=true;
            o.w->seating=6.*(1.-ease((k-bridge->fault-bridge->duration())/600.));
            if(!o.w->step(0,out)) return 32;
        }else{
            int status=bridge->step(k,trip!=0,true,goal,actor,last,out,info);
            if(status) return status;
        }
        // The return controller can differ sharply from the actor at the
        // very first fault tick. Crossfade over 50 ms without relaxing the
        // raw controller constraints or the packet-to-packet change guard.
        if(bridge->fault>=75 && k-bridge->fault<25){
            double w=ease((k-bridge->fault)/25.);
            for(int j=0;j<29;j++){
                out[j]=w*out[j]+(1.-w)*bridge->start[j];
            }
        }
        diag[5]=bridge->fault;
        diag[6]=max(abs(info[0]),abs(info[1]));
        diag[7]=gate;
        diag[8]=holding;
        // First 150 ms have zero lift. Preserve the service PD law at k=0
        // and transition continuously even when gains and velocity differ.
        const double a=ease(k/75.);
        DeskPD enc{};
        if(!enc.encode(c,d,out)) return 45;
        for(int j=0;j<29;j++){
            const double *h=hold+5*j;
            double *p=pd+5*j;
            p[2]=(1.-a)*h[2]+a*c.pk[j];
            p[3]=(1.-a)*h[3]+a*c.pd[j];
            p[0]=((1.-a)*h[2]*h[0]+a*c.pk[j]*enc.q[j])/p[2];
            p[1]=p[3]>0?(1.-a)*h[3]*h[1]/p[3]:0.;
            p[4]=(1.-a)*h[4]+a*enc.ff[j];
            double u=p[2]*(p[0]-sample.q[j])+p[3]*(p[1]-sample.dq[j])+p[4];
            if(!safe(c,j,u) || !(abs(p[4])<=c.limit[j])) return 59;
            diag[9]=max(diag[9],abs(out[j]-last[j]));
            diag[10]=max(diag[10],abs(u-last[j]));
            if(!k && abs(out[j]-last[j])>min(10.,.4*c.limit[j])) return 61;
            if(abs(u-last[j])>min(10.,.4*c.limit[j])) return 62;
            last[j]=u;
        }
        diag[11]=max(abs(last[4]),abs(last[10]));
        tick++;
        return 0;
    }
};

extern "C" Field* field_create(Observer *o){
    return o && !o->e.started && !o->w && o->loaded && o->reserve ? new Field(*o):nullptr;
}
extern "C" void field_destroy(Field *f){delete f;}
extern "C" int field_step(Field *f,const double *x,double dt,const double *hold,
                          const double *target,const double *gravity,int trip,int frame,
                          double *pd,double *diag){
    if(!f || !x || !hold || !target || !gravity || !pd || !diag) return 50;
    if(f->error) return f->error;
    fill_n(diag,12,0.);
    return f->error=f->step(x,dt,hold,target,gravity,trip,frame,pd,diag);
}

#include "clock.hpp"
extern "C" int field_gains(Field *f,const double *kp,const double *kd){
    if(!f || !kp || !kd) return 0;
    for(int j=0;j<29;j++)
        if(!(abs(kp[j]-f->o.c.pk[j])<1.e-4 && abs(kd[j]-f->o.c.pd[j])<1.e-4)) return 0;
    return 1;
}
