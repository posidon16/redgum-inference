// Offline replay. Change transfer eligibility using only the current
// request's decode step. The prompt always uses the existing policy.
struct Admission {
    int warm=0,limit=16;
    float early=2,late=2;
    Policy apply(Policy p,int i)const{
        if(i>=0){
            p.min_gain=i<warm?early:late;
            if(i>=warm)p.limit=limit;
        }
        return p;
    }
    void prefix()const{
        printf("warm=%d cap=%d early=%.2f late=%.2f ",warm,limit,early,late);
    }
};
inline Admission admission;

