// G1, level ground. Only the sample and static geometry enter this estimator.
// No contacts, truth pose, mocap, applied forces or simulated accelerations.
struct Sample {
    double q[29],dq[29],tau[29],quat[4],gyro[3];
};
static_assert(sizeof(Sample)==94*sizeof(double));
struct Estimate {
    const mjModel *m;
    mjData *d;
    const Config &c;
    double f[2]{}, stance[2][3]{}, init[4]{}, last[2]{}, spread=0;
    bool started=false, both=false;
    Estimate(const mjModel *model,mjData *data,const Config &cfg):m(model),d(data),c(cfg){
        if(!d) return;
        // Fixed Revo2 grasp. No finger encoders on the lowstate topic.
        const double fingers[]={1.57,.40,.40,.90,1.04,1.01,1.17,.97,1.12,.80,.92};
        for(int j:{29,47}) copy_n(fingers,11,d->qpos+j);
    }

    bool update(const Sample &s,double dt){
        if(!(dt>0 && dt<=.2 && abs(mju_norm(s.quat,4)-1.)<.02 && mju_norm3(s.gyro)<15)) return false;
        for(int i=0;i<29;i++){
            if(!(s.q[i]>=c.lo[i]-.02 && s.q[i]<=c.hi[i]+.02 &&
                 abs(s.dq[i])<40 && abs(s.tau[i])<=c.limit[i]*1.25)) return false;
            d->qpos[c.q[i]]=s.q[i];
            d->qvel[c.v[i]]=s.dq[i];
        }
        if(!started){
            double R[9];
            mju_quat2Mat(R,s.quat);
            double half=-.5*atan2(R[3],R[0]);
            init[0]=cos(half); init[3]=sin(half);
        }
        mju_mulQuat(d->qpos+3,init,s.quat);
        mju_normalize4(d->qpos+3);
        copy_n(s.gyro,3,d->qvel+3);
        fill_n(d->qpos,3,0.);
        fill_n(d->qvel,3,0.);
        mj_kinematics(m,d);
        mj_comPos(m,d);
        mj_comVel(m,d);
        mj_passive(m,d);
        mj_rne(m,d,0,d->qfrc_bias);
        double vel[2][3]{}, rel[2][3]{}, raw[2]{};
        for(int i=0;i<2;i++){
            int body=c.feet[i];
            double J[6][NV],A[36]{},b[6]{},w[6],off[3]={0,0,-.035};
            mju_add3(rel[i],d->xpos+3*body,off);
            mj_jac(m,d,*J,J[3],rel[i],body);
            for(int l=0;l<3;l++) vel[i][l]=-mju_dot(J[l],d->qvel,NV);
            // Quasi-static external wrench from J_leg^T w = h_leg - tau.
            for(int j=6*i;j<6*i+6;j++){
                int v=c.v[j];
                for(int a=0;a<6;a++){
                    b[a]+=J[a][v]*(d->qfrc_bias[v]-d->qfrc_passive[v]-s.tau[j]);
                    for(int l=0;l<6;l++) A[6*a+l]+=J[a][v]*J[l][v];
                }
            }
            for(int j=0;j<6;j++) A[7*j]+=1e-5;
            if(mju_cholFactor(A,6,1e-12)!=6) return false;
            mju_cholSolve(w,A,b,6);
            raw[i]=w[2];
            if(!isfinite(raw[i])) return false;
            f[i]+=(!started?1.:dt/(dt+.010))*(raw[i]-f[i]);
        }
        double sum=f[0]+f[1], diff[3];
        mju_sub3(diff,vel[0],vel[1]);
        spread=mju_norm3(diff);
        both=sum>240 && sum<470 && min(f[0],f[1])>=max(50.,sum*.15) &&
             min(raw[0],raw[1])>35 && abs(rel[0][2]-rel[1][2])<.010 && spread<.10;
        // Transfer anchors only when the foot is loaded. Absolute odometry can
        // drift in swing. The WBC is disabled there and re-anchors after settling.
        double weight[2]{};
        for(int i=0;i<2;i++){
            weight[i]=both?1.:pow(clamp(f[i]/200.,0.,1.),4);
            if(!started || last[i]<.05){
                for(int j=0;j<3;j++) stance[i][j]=j==2?0.:rel[i][j]+(started?prev[j]:0.);
            }
        }
        if(weight[0]+weight[1]<.01) return false;
        for(int j=0;j<3;j++){
            for(int i=0;i<2;i++){
                double a=weight[i]/(weight[0]+weight[1]);
                d->qpos[j]+=a*(stance[i][j]-rel[i][j]);
                d->qvel[j]+=a*vel[i][j];
            }
            prev[j]=d->qpos[j];
        }
        copy_n(weight,2,last);
        mj_kinematics(m,d);
        mj_comPos(m,d);
        mj_crb(m,d);
        mj_comVel(m,d);
        mj_passive(m,d);
        mj_rne(m,d,0,d->qfrc_bias);
        // Fixed near-handle calibration from wrist mid-point to tray center.
        double offset[3]={.196,0.,-.087},p[3],q[4],q2[4];
        mju_mat2Quat(q,d->xmat+9*c.hands[0]);
        mju_mat2Quat(q2,d->xmat+9*c.hands[1]);
        mju_addToScl(q,q2,mju_dot(q,q2,4)<0?-1.:1.,4);
        mju_normalize4(q);
        mju_rotVecQuat(p,offset,q);
        for(int i=0;i<2;i++) mju_addToScl3(p,d->xpos+3*c.hands[i],.5);
        copy_n(p,3,d->xpos+3*c.tray);
        mju_quat2Mat(d->xmat+9*c.tray,q);
        started=true;
        return true;
    }
    double prev[3]{};
};
