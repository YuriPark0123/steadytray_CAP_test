// Assistance is restricted to bilateral support. No fixed-foot task in swing.
// x and y in the QP are in the simulation world frame (all trials face +x).
struct BalanceAssist {
    WBC &ctl;
    double authority;
    int settled=0, restored=-1;
    bool walking=false;
    int departure=-1;
    double lateral0=0;
    explicit BalanceAssist(WBC &w,double gain):ctl(w),authority(gain){}

    bool step(int k, double cmd, double *tau, double *log,const Estimate *estimate=nullptr){
        const auto &c=ctl.c;
        auto d=ctl.d;
        auto R=d->xmat+9*c.pelvis;
        double roll=estimate?atan2(R[7],R[8])*180/M_PI:log[5];
        double lateral=estimate?1000*(d->qpos[1]-.5*(d->xpos[3*c.feet[0]+1]+d->xpos[3*c.feet[1]+1])):log[7];
        if(k==1300){
            ctl.anchor(false);
            lateral0=lateral;
        }
        const bool support=estimate?estimate->both:min(log[8],log[9])>=.15*(log[8]+log[9]) &&
                           min(log[8],log[9])>=50.;
        if(cmd!=0.){
            if(!walking) departure=k;
            walking=true;
            settled=0;
            restored=-1;
        }
        if(!support){
            // Invalidate the double-support target even on unexpected unloading.
            walking=true;
            departure=-1;
            settled=0;
            restored=-1;
        }
        if(walking && cmd==0.){
            const bool quiet=support && hypot(d->qvel[0],d->qvel[1])<.05 && abs(roll)<3;
            settled=quiet?settled+1:0;
            if(settled>=75){
                walking=false;
                restored=k;
                ctl.anchor(true);
                // Keep the fore-aft stopping point. Recenter laterally toward
                // the original relative stance, bounded to 20 mm per landing.
                const double correction=clamp(.001*(lateral0-lateral),-.020,.020);
                ctl.base[1]+=correction;
                ctl.com[1]+=correction;
            }
        }
        double factor=walking?(departure<0?0.:1.-ease((k-departure)/135.)):
                               (restored<0?1.:ease((k-restored)/200.));
        double w=authority*factor;
        log[50]=w;
        log[51]=support;
        log[52]=restored>=0;
        log[53]=cmd;
        log[54]=1000*(d->qpos[0]-ctl.base[0]);
        log[55]=1000*(d->subtree_com[3*c.pelvis]-ctl.com[0]);
        if(w<=0.) return true;
        double projected[29];
        log[56]=ns();
        if(!ctl.step(k,projected,tau,w)) return false;
        if(ctl.reserve && k<1925){
            log[59]=ctl.ankle_demand[0];
            log[60]=ctl.ankle_demand[1];
            log[61]=ctl.reallocated;
        }
        log[57]=ns();
        for(int j=0;j<29;j++){
            const double delta=w*(projected[j]-tau[j]);
            log[58]=max(log[58],abs(delta));
            tau[j]+=delta;
        }
        return true;
    }
};
