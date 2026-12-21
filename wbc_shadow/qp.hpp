// Unit-specific fixed-size equivalent of ../controller.py. No allocation in solve().
constexpr int NV=69, N=47, NE=18, NG=80, MAXK=93;
using Row=double[N];

struct Config {
    int q[29],v[29],act[29], feet[2], hands[2], posts[2];
    int pelvis,tray,obj,desk,floor_id,plate,site,weld;
    double kp[29],kd[29],limit[29],goal[29],lo[29],hi[29],pk[29],pd[29];
    double planes[22][N],bounds[22],height;
};

static double ease(double x){
    x=clamp(x,0.,1.);
    return x*x*x*(10-15*x+6*x*x);
}

struct QP {
    Row H[N]{}, E[NE]{},G[NG]{};
    double b[N]{}, f[NE]{},h[NG]{};
    double K[MAXK][MAXK+1];
    int active[28]{};
    void task(const double* a,double y,double w){
        for(int i=0;i<N;i++) if(a[i]!=0){
            const double p=a[i]*w*w;
            b[i]+=p*y;
            for(int j=0;j<N;j++) H[i][j]+=p*a[j];
        }
    }
    bool solve(double *x){
        int n=0;
        for(int iter=0;iter<28;iter++){
            int size=N+NE+n;
            for(int i=0;i<N;i++){
                copy_n(H[i],N,K[i]);
                K[i][size]=b[i];
            }
            for(int i=0;i<NE+n;i++){
                auto a=i<NE?E[i]:G[active[i-NE]];
                for(int j=0;j<N;j++) K[N+i][j]=K[j][N+i]=a[j];
                fill(K[N+i]+N,K[N+i]+size,0.);
                K[N+i][size]=i<NE?f[i]:h[active[i-NE]];
            }
            // Partial pivoting, then reject poor primal or dual residuals.
            for(int i=0;i<size;i++){
                int p=i;
                for(int j=i+1;j<size;j++) if(abs(K[j][i])>abs(K[p][i])) p=j;
                if(abs(K[p][i])<1e-14) return false;
                if(p!=i) swap_ranges(K[i]+i,K[i]+size+1,K[p]+i);
                for(int j=i+1;j<size;j++){
                    double m=K[j][i]/K[i][i];
                    if(m!=0) for(int k=i+1;k<=size;k++) K[j][k]-=m*K[i][k];
                }
            }
            double y[MAXK]{};
            for(int i=size-1;i>=0;i--){
                double t=K[i][size];
                for(int j=i+1;j<size;j++) t-=K[i][j]*y[j];
                y[i]=t/K[i][i];
                if(!isfinite(y[i])) return false;
            }
            int bad=-1;
            for(int i=0;i<n;i++) if(y[N+NE+i]<-1e-7 &&
                    (bad<0 || y[N+NE+i]<y[N+NE+bad])) bad=i;
            if(bad>=0){
                for(int j=bad;j<n-1;j++) active[j]=active[j+1];
                n--;
                continue;
            }
            double err=1e-7;
            for(int i=0;i<NG;i++){
                double v=mju_dot(G[i],y,N)-h[i];
                if(!isfinite(v)) return false;
                if(v>err){err=v; bad=i;}
            }
            if(bad>=0){ active[n++]=bad; continue; }
            for(int i=0;i<NE+n;i++){
                auto a=i<NE?E[i]:G[active[i-NE]];
                if(!(abs(mju_dot(a,y,N)-(i<NE?f[i]:h[active[i-NE]]))<=1e-5)) return false;
            }
            for(int i=0;i<N;i++){
                double t=mju_dot(H[i],y,N)-b[i];
                for(int j=0;j<NE;j++) t+=E[j][i]*y[N+j];
                for(int j=0;j<n;j++) t+=G[active[j]][i]*y[N+NE+j];
                if(!(abs(t)<=1e-5)) return false;
            }
            copy_n(y,N,x);
            return true;
        }
        return false;
    }
};

static void rotvec(double* v,const double* mat){
    double q[4];
    mju_mat2Quat(q,mat);
    mju_quat2Vel(v,q,1.);
}

struct WBC {
    const mjModel *m;
    mjData *d;
    const Config &c;
    double base[3],com[3],foot[2][3],z0,goal[29],old[12][NV]{};
    int idx[35];
    WBC(const mjModel* model,mjData* data,const Config &cfg):m(model),d(data),c(cfg){
        copy_n(d->qpos,3,base);
        copy_n(d->subtree_com+3*c.pelvis,3,com);
        for(int i=0;i<2;i++) copy_n(d->xpos+3*c.feet[i],3,foot[i]);
        z0=d->xpos[3*c.tray+2];
        copy_n(c.goal,29,goal);
        for(int i=0;i<35;i++) idx[i]=i<6?i:c.v[i-6];
    }
    // Capture a new local reference after walking. Never pull the pelvis
    // back toward the old table position. Reset Jdot at a new contact epoch.
    void anchor(bool reset){
        copy_n(d->qpos,3,base);
        copy_n(d->subtree_com+3*c.pelvis,3,com);
        for(int i=0;i<2;i++) copy_n(d->xpos+3*c.feet[i],3,foot[i]);
        fresh=reset;
        if(reset){
            // Capture yaw at the new footholds, not the heading before walking.
            for(int i=0;i<3;i++){
                double rv[3];
                rotvec(rv,d->xmat+9*(i<2?c.feet[i]:c.pelvis));
                yaw[i]=rv[2];
            }
        }
    }
    // Freeze a bounded fraction of initial pelvis pitch. Foot normals, roll,
    // yaw anchoring and all limits remain unchanged, including after walking.
    double pitch_reference=0.;
    bool set_standing_pitch(double fraction){
        if(!(fraction>=0 && fraction<=1)) return false;
        double rv[3];
        rotvec(rv,d->xmat+9*c.pelvis);
        if(!isfinite(rv[1])) return false;
        const double bound=2.*M_PI/180.;
        pitch_reference=clamp(fraction*rv[1],-bound,bound);
        return true;
    }
    // Optional soft continuity cost inside the constrained QP at policy entry.
    double ankle_continuity=0.,previous_ankle[2]{};
    bool track_ankles(int k,double weight,const double *applied){
        ankle_continuity=0.;
        if(!(weight>=0. && weight<=1.)) return false;
        if(!weight || k<1300 || k>=1925) return true;
        if(!applied) return false;
        for(int side=0;side<2;side++){
            int i=4+6*side;
            if(!(abs(applied[i])<=c.limit[i]+1.e-6)) return false;
            previous_ankle[side]=applied[i];
        }
        ankle_continuity=weight;
        return true;
    }
    bool settle_before_walk=false;
    // Optional double-support guard. The original solution remains visible.
    bool reserve=false;
    bool desk_support=false;
    double seating=0.,hold_share=0.,hold_pd[29]{};
    double ankle_demand[2]{};
    bool reallocated=false;
    static constexpr double soft=17.5, budget=18.;

    bool fresh=false;
    double yaw[3]{};
    bool step(int k, double* tau, const double* policy=nullptr,double blend=1.){
        QP s;
        double M[NV*NV],J[12][NV],C[3][NV],L[3][NV],load[35]{},bias[35];
        Row dyn[35]{};
        double t=k*.002,z=c.height*ease((t-.15)/1.6);
        double estimated=9.81*(m->body_mass[c.tray]+m->body_mass[c.obj])*ease((t-.15)/.65);
        const auto center=d->xpos+3*c.tray;
        double hand_dz=0.;
#if mjVERSION_HEADER == 326
        mj_fullM(m,M,d->qM);
#elif mjVERSION_HEADER == 4001000 && (defined(DESK_REPLAY) || defined(FIELD_DESK))
        mj_fullM(m,d,M);
#else
#error Unsupported MuJoCo version for this build
#endif
        mj_jacSubtreeCom(m,d,*C,c.pelvis);
        for(int i=0;i<2;i++){
            auto p=d->xpos+3*c.feet[i];
            double point[3]={p[0],p[1],0.},rv[3];
            mj_jac(m,d,J[6*i],J[6*i+3],point,c.feet[i]);
            mj_jac(m,d,*L,nullptr,center,c.hands[i]);
            if(desk_support) hand_dz+=.5*mju_dot(L[2],d->qvel,NV);
            for(int j=0;j<35;j++) load[j]+=.5*L[2][idx[j]];
            rotvec(rv,d->xmat+9*c.feet[i]);
            rv[2]-=yaw[i];
            for(int j=0;j<6;j++){
                int a=6*i+j;
                double acc=j<3?1800*(foot[i][j]-p[j]):-1600*rv[j-3];
                for(int l=0;l<NV;l++){
                    acc-=72*J[a][l]*d->qvel[l];
                    if(k && !fresh) acc-=(J[a][l]-old[a][l])*d->qvel[l]*500.;
                    old[a][l]=J[a][l];
                }
                s.f[6+a]=acc;
                for(int l=0;l<35;l++) s.E[6+a][l]=J[a][idx[l]];
            }
        }
        fresh=false;
        for(int i=0;i<35;i++){
            bias[i]=d->qfrc_bias[idx[i]]-d->qfrc_passive[idx[i]]+load[i]*estimated;
            for(int j=0;j<35;j++) dyn[i][j]=M[idx[i]*NV+idx[j]];
            for(int j=0;j<12;j++) dyn[i][35+j]=-J[j][idx[i]];
            s.H[i][i]=1.e-6;
        }
        const double reg[]={2e-5,2e-5,1e-6,.002,.0001,.001};
        for(int i=35;i<N;i++) s.H[i][i]=reg[(i-35)%6];
        double rv[3];
        rotvec(rv,d->xmat+9*c.pelvis);
        rv[2]-=yaw[2];
        rv[1]-=pitch_reference;
        for(int i=0;i<6;i++){
            copy_n(dyn[i],N,s.E[i]);
            s.f[i]=-bias[i];
            double des=i<3?(i==2?600:95)*(base[i]-d->qpos[i])-(i==2?45:19)*d->qvel[i]
                          :-800*rv[i-3]-52*d->qvel[i];
            if(policy && i==0){
                // Increase fore-aft damping only during the two-foot transfer.
                // Return to normal gains before the walking policy takes over.
                double w=settle_before_walk && k>=1300 ? 1.-ease((k-1525)/350.) : 0.;
                des=(155+145*w)*(base[0]-d->qpos[0])-(26+9*w)*d->qvel[0];
            }
            Row a{};
            a[i]=1;
            s.task(a,des,i<2?4:2);
        }
        for(int i=0;i<2;i++){
            Row a{};
            for(int j=0;j<35;j++) a[j]=C[i][idx[j]];
            s.task(a,80*(com[i]-d->subtree_com[3*c.pelvis+i])-17*mju_dot(C[i],d->qvel,NV),1);
        }
        if(policy){
            // Preserve the actor's upper-body efforts. Lower-body tracking is
            // soft so the QP can regulate the pelvis, CoM and foot wrenches.
            for(int i=0;i<29;i++)
                s.task(dyn[6+i],policy[i]-bias[6+i],i<12?.040:4.);
            if(ankle_continuity>0 && k>=1300 && k<1925){
                double phase=settle_before_walk?(k-1425)/150.:(k-1600)/325.;
                double weight=ankle_continuity*(1.-ease(phase));
                for(int side=0;side<2;side++){
                    int a=6+4+6*side;
                    s.task(dyn[a],previous_ankle[side]-bias[a],weight);
                }
            }
        } else for(int i=12;i<29;i++){
            double p=c.kp[i]*(goal[i]-d->qpos[c.q[i]])-c.kd[i]*d->qvel[c.v[i]]
                +d->qfrc_bias[c.v[i]]+load[6+i]*estimated;
            if(i>=15) p+=load[6+i]*clamp(350*(z-center[2]+z0),-7.,7.);
            if(desk_support){
                if(i>=15){
                    double damping=clamp(75.*hand_dz,-4.,4.)*ease((k-875)/125.);
                    p-=(seating+damping)*load[6+i];
                }
                p+=hold_share*(hold_pd[i]-p);
            }
            s.task(dyn[6+i],p-bias[6+i],4);
        }
        Row a{};
        a[37]=1; a[43]=-1;
        s.task(a,0,policy?.012:.002);
        memcpy(s.G,c.planes,sizeof c.planes);
        memcpy(s.h,c.bounds,sizeof c.bounds);
        for(int i=0;i<29;i++) for(int j=0;j<2;j++){
            int row=22+i+j*29,sign=j?-1:1;
            for(int l=0;l<N;l++) s.G[row][l]=sign*dyn[i+6][l];
            double limit=policy && (i==4 || i==10)?min(19.,c.limit[i]):c.limit[i];
            if(desk_support && !policy && (i==4 || i==10)) limit=min(limit,17.25);
            s.h[row]=limit-sign*bias[6+i];
        }
        Row x;
        if(!s.solve(x)) return false;
        auto value=[&](int i){ return mju_dot(dyn[6+i],x,N)+bias[6+i]; };
        reallocated=false;
        for(int side=0;side<2;side++) ankle_demand[side]=value(4+6*side);
        if(reserve && policy && (k==0 || (k>=1300 && k<1925))){
            if(!(blend>0. && blend<=1.)) return false;
            for(int i:{4,10}){
                const double raw=value(i), mixed=blend*raw+(1.-blend)*policy[i];
                if(!(isfinite(raw) && isfinite(mixed))) return false;
                if(max(abs(raw),abs(mixed))>soft){
                    // Reduce demand inside the wrench QP. Do not clip a joint
                    // after solving for the two feet and floating base.
                    s.task(dyn[6+i],copysign(soft,raw)-bias[6+i],.40);
                    reallocated=true;
                }
                for(int j=0;j<2;j++){
                    const int row=22+i+j*29, sign=j?-1:1;
                    const double mixed_bound=(budget-sign*(1.-blend)*policy[i])/blend;
                    s.h[row]=min(s.h[row],min(budget,mixed_bound)-sign*bias[6+i]);
                }
            }
            if(reallocated){
                // Retain the original all-joint validation even when a second
                // solve replaces the first solution before the caller sees it.
                for(int i=0;i<29;i++) if(!(abs(value(i))<=c.limit[i]+1.e-6)) return false;
                if(!s.solve(x)) return false;
            }
            for(int i:{4,10}){
                if(!(abs(value(i))<=budget+1.e-6 &&
                     abs(blend*value(i)+(1.-blend)*policy[i])<=budget+1.e-6)) return false;
            }
        }
        for(int i=0;i<29;i++) tau[i]=value(i);
        return true;
    }
};
