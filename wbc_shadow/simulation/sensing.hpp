// Sensor emulator and score-only diagnostics. No plant pointer goes to Estimate.
struct Sensing {
    const Config &c;
    const mjModel *m;
    mjData *plant;
    Estimate e;
    int mode;
    const double *trace;
    double zero[3]{}, truth[3]{},com[3]{},real[3]{};
    Sample history[5]{}, latest{};
    uint32_t seed=541;
    double noise(){
        seed=1664525u*seed+1013904223u;
        return double(seed)/2147483648.-1.;
    }
    bool sample(int k,double* log){
        Sample &s=history[k%5];
        for(int i=0;i<29;i++){
            s.q[i]=plant->qpos[c.q[i]];
            s.dq[i]=plant->qvel[c.v[i]];
            s.tau[i]=plant->qfrc_actuator[c.v[i]];
            if(mode>=2 && mode<=5){
                s.q[i]+=.00010*noise();
                s.dq[i]+=.005*noise();
                s.tau[i]+=.25*noise();
            }
        }
        copy_n(plant->qpos+3,4,s.quat);
        copy_n(plant->qvel+3,3,s.gyro);
        if(mode>=2 && mode<=5){
            for(double &v:s.gyro) v+=.005*noise();
            double delta[3]={.0002*noise(),.001+.0002*noise(),0.};
            mju_quatIntegrate(s.quat,delta,1.);
        }
        Sample measured{};
        if(mode==6){
            const double *row=trace+94*k;
            log[12]=1000.*row[0];
            if(!(row[0]>=0 && row[0]<=.004)) return false;
            // Latest arrival, linear interpolation of the plant at its sample time.
            // At startup there is no earlier simulated state.
            double lag=min(row[0]*500.,double(k));
            int j=int(lag);
            const auto &a=history[(k-j)%5];
            const auto &b=history[max(0,k-j-1)%5];
            auto blend=[=](double x,double y){return x+(lag-j)*(y-x);};
            for(int i=0;i<29;i++){
                measured.q[i]=blend(a.q[i],b.q[i])+row[1+i];
                measured.dq[i]=blend(a.dq[i],b.dq[i])+row[30+i];
                measured.tau[i]=blend(a.tau[i],b.tau[i])+row[59+i];
            }
            for(int i=0;i<4;i++) measured.quat[i]=blend(a.quat[i],b.quat[i]);
            mju_normalize4(measured.quat);
            mju_quatIntegrate(measured.quat,row+88,1.);
            for(int i=0;i<3;i++) measured.gyro[i]=blend(a.gyro[i],b.gyro[i])+row[91+i];
        }
        if(mode==5 && k==1500) s.quat[0]=NAN;
        auto start=ns();
        latest=mode==6?measured:history[max(0,k-(mode==3?1:mode==4?2:0))%5];
        if(!e.update(latest,.002)) return false;
        log[0]=(ns()-start)*1e-6;
        auto p=e.d;
        if(k==1300){
            copy_n(p->qpos,3,zero);
            copy_n(plant->qpos,3,truth);
            copy_n(p->subtree_com+3*c.pelvis,3,com);
            copy_n(plant->subtree_com+3*c.pelvis,3,real);
        }
        log[1]=e.f[0]; log[2]=e.f[1]; log[3]=e.both; log[4]=e.spread;
        if(k>=1300) for(int j=0;j<3;j++){
            log[5+j]=1000*((p->qpos[j]-zero[j])-(plant->qpos[j]-truth[j]));
            log[8+j]=1000*((p->subtree_com[3*c.pelvis+j]-com[j])-
                        (plant->subtree_com[3*c.pelvis+j]-real[j]));
        }
        return true;
    }
};
