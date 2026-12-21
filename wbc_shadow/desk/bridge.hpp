// Stationary desk experiment. No RPC, SDK, actuator or clock access.
// Inputs are 500 Hz measurements, IK goals, learned effort and the previous
// accepted effort. Both the plant and the file-only runner use this kernel.
struct DeskBridge {
    WBC &w;
    double path[1300][29]{}, held[29]{}, stopped[29]{}, start[29]{};
    double pitch;
    int next=0, fault=-1, top=0;
    explicit DeskBridge(WBC &controller):w(controller),pitch(w.pitch_reference){w.desk_support=true;}
    int duration() const { return 200+top+400; }
    int reverse(int k) const {return max(0,top-max(0,k-fault-200));}

    int step(int k,bool trip,bool supported,const double *goal,const double *policy,
             const double *applied,double *out,double *diag){
        const auto &c=w.c;
        auto d=w.d;
        if(k!=next++ || !supported || k>4425 || (fault<0 && k>=1925)) return 34;
        if(trip && fault<0){
            if(k<1) return 35;
            fault=k;
            top=min(k-1,1299);
            for(int i=0;i<29;i++){
                stopped[i]=d->qpos[c.q[i]];
                start[i]=applied[i];
            }
        }
        const int at=fault<0?k:reverse(k);
        w.pitch_reference=pitch*(1.-ease((at-75)/800.));
        if(fault>=0) w.pitch_reference+=(clamp(pitch/.65,-2.*M_PI/180.,2.*M_PI/180.)-pitch)*
            (1.-ease(at/400.))*ease((k-fault)/200.);
        w.ankle_continuity=0;
        if(fault>=0){
            // A late actor/IK/camera message cannot restart this sequence.
            // Blend the last support into the height controller, then use
            // the saved IK goals backwards with fresh dynamics every tick.
            copy_n(path[at],29,w.goal);
            w.hold_share=1.-ease((k-fault)/200.);
            w.seating=6.*(1.-ease(at/300.))*ease((k-fault)/200.);
            for(int j=0;j<29;j++)
                w.hold_pd[j]=start[j]+c.kp[j]*(stopped[j]-d->qpos[c.q[j]])-c.kd[j]*d->qvel[c.v[j]];
            if(!w.step(at,out)) return 32;
        }else if(k<1300){
            copy_n(goal,29,path[k]);
            copy_n(goal,29,w.goal);
            if(!w.step(k,out)) return 12;
            if(k==1299) copy_n(out,29,held);
        }else{
            if(k==1300) w.anchor(false);
            if(!w.track_ankles(k,.4,applied)) return 31;
            double u[29], factor=ease((k-1300)/125.);
            for(int i=0;i<29;i++) u[i]=held[i]*(1.-factor)+policy[i]*factor;
            if(!w.step(k,out,u,.95)) return 32;
            for(int i=0;i<29;i++) out[i]=.95*out[i]+.05*u[i];
            for(int i=0;i<2;i++){
                diag[i]=w.ankle_demand[i];
                if(!(abs(diag[i])<WBC::budget)) return 41;
            }
            diag[2]=w.reallocated;
        }
        for(int i=0;i<29;i++){
            if(!(abs(out[i])<=c.limit[i])) return 17;
            if((i==4 || i==10) && abs(out[i])>=WBC::budget-1.e-6) return 41;
        }
        return 0;
    }
};

// Represent the effort at the measurement point with PD + feed-forward.
// Motor effort is re-evaluated at the *later* simulated state, after delay.
struct DeskPD {
    double q[29],ff[29];
    bool encode(const Config &c,const mjData *e,const double *u){
        for(int i=0;i<29;i++){
            q[i]=e->qpos[c.q[i]];
            ff[i]=u[i]+c.pd[i]*e->qvel[c.v[i]];
            if(!(q[i]>=c.lo[i] && q[i]<=c.hi[i] && abs(ff[i])<=c.limit[i])) return false;
        }
        return true;
    }
    double effort(const Config &c,int i,const mjData *d) const {
        return ff[i]+c.pk[i]*(q[i]-d->qpos[c.q[i]])-c.pd[i]*d->qvel[c.v[i]];
    }
};
