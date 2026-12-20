#pragma once
#include <immintrin.h>
#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <istream>

namespace flash {
struct Move{int in,out;};
struct Policy {
    float decay=.97f;
    float history=.25f;
    float min_gain=1.f;
    float prompt_weight=32.f;
    int limit=16;
    float relative=1.f;
    float single_weight=1.f;
};
class Heat {
    static constexpr int total=layers*experts;
    Policy policy;
    alignas(64) float prior[total]{};
    bool biased=false;
    alignas(64) float recent[total]{},past[total]{},value[total]{};
    struct Candidate{int id;float score;};
    std::array<Candidate,total> candidates;
    alignas(64) int last[total]{},tick[layers]{};
    alignas(64) float burst[total]{};
    float strength=0;
public:
    // Count visits within two committed positions separately. The
    // adjustment is only for placement. Temporary uploads and the
    // router continue to consult their original scores and weights.
    void recurrence(bool enabled){
        strength=enabled?4.f:0.f;
        if(!strength)return;
        std::fill_n(tick,layers,0);
        std::fill_n(last,total,0);
        std::fill_n(burst,total,0.f);
    }
    explicit Heat(Policy p={}):policy(p){}
    float score(int id)const{return value[id];}
    float priority(int id)const{return biased?value[id]+prior[id]:value[id];}
    void configure(Policy p){policy=p;}
    // The calibration order provides a small preference for the experts
    // used throughout the calibration set. The observed traffic still
    // determines promotion and each move must pass the normal gain test.
    void initialize_prior(std::istream& stream){
        bool seen[total]{};
        for(int j=0;j<total;j++){
            int k;
            require(bool(stream>>k) && k>=0 && k<total && !seen[k],"expert prior");
            seen[k]=true;
            prior[k]=.22f*std::log2((total+256.f)/(j+256.f));
        }
        biased=true;
    }
    // Apply once at a request boundary. Keep the occupied slots until
    // new observations justify a normal swap.
    void retain(float fraction){
        require(fraction>=0.f && fraction<=1.f,"history fraction");
        if(fraction==1.f)return;
        for(int j=0;j<total;j++){
            recent[j]*=fraction;past[j]*=fraction;
            value[j]=recent[j]+policy.history*past[j];
        }
    }
    void observe(int l,int n,const u16* counts){
        int start=l*experts;
        float gain=n==1?1.f:std::min(1.f,policy.prompt_weight/n);
        float decay=n==1?policy.decay:0.3f;
        for(int i=0;i<experts;i++){
            int j=start+i;
            float bonus=counts[i]*gain;
            recent[j]=recent[j]*decay+bonus;
            past[j]=past[j]*.997f+bonus;
            value[j]=recent[j]+policy.history*past[j];
        }
    }
    __attribute__((always_inline)) void observe_token(int l,const int* ids){
        u16 visits[experts]{};
        for(int i=0;i<chosen;i++)visits[ids[i]]=1;
        observe(l,1,visits);
        if(strength){
            int base=l*experts,t=++tick[l];
            for(int i=base;i<base+experts;i++)burst[i]*=policy.decay;
            for(int k=0;k<chosen;k++){
                int i=base+ids[k];
                if(last[i] && t-last[i]<=2)burst[i]+=1.f;
                last[i]=t;
            }
        }
    }
    // In the one-miss case a promotion saves only the part that
    // did not overlap GPU work. With zero misses a demotion would
    // incur that same smaller cost. Ignore the distinction unless
    // a specific weighting has been selected for this placement.
    template<class Locations>void observe_route(int l,const int* ids,const Locations& map,int hit){
        observe_token(l,ids);
        if(policy.single_weight==1.f || hit<chosen-1)return;
        for(int i=0;i<chosen;i++){
            int j=l*experts+ids[i];
            if(hit==chosen || map[j]<0){
                recent[j]-=1.f-policy.single_weight;
                value[j]=recent[j]+policy.history*past[j];
            }
        }
    }
    template<class Locations>int select(const Locations& location,Move* plan){
        if(!policy.limit)return 0;
        if(biased && policy.relative>0)
            return strength?filtered<true>(location,plan):filtered<false>(location,plan);
        int a=0,b=total;
        for(int i=0;i<total;i++){
            auto score=biased?value[i]+prior[i]:value[i];
            if(strength && last[i])score+=strength*((value[i]-burst[i])/(2.f+value[i]));
            if(location[i]<0)candidates[a++]={i,-score};
            else candidates[--b]={i,score};
        }
        return choose(a,b,plan);
    }
private:
    // The minimum resident score bounds the best possible eviction.
    // A CPU expert below the resulting threshold cannot win any exchange.
    // Include all near-minimum residents. If there are too few of those,
    // rescan the resident side before sorting. Ties use the original IDs.
    alignas(64) float scratch[total];
    template<bool adjust,class Locations>
    int filtered(const Locations& location,Move* plan){
        const int* map=&location[0];
        __m256 minimum=_mm256_set1_ps(INFINITY);
        const auto scale=_mm256_set1_ps(strength);
        for(int i=0;i<total;i+=8){
            auto host=_mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(map+i)));
            auto v=_mm256_loadu_ps(value+i);
            auto score=_mm256_add_ps(v,_mm256_loadu_ps(prior+i));
            if constexpr(adjust){
                auto gap=_mm256_sub_ps(v,_mm256_loadu_ps(burst+i));
                auto diff=_mm256_div_ps(gap,_mm256_add_ps(_mm256_set1_ps(2.f),v));
                auto unused=_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(last+i)),_mm256_setzero_si256());
                auto change=_mm256_andnot_ps(_mm256_castsi256_ps(unused),_mm256_mul_ps(scale,diff));
                score=_mm256_add_ps(score,change);
            }
            _mm256_store_ps(scratch+i,score);
            minimum=_mm256_blendv_ps(_mm256_min_ps(minimum,score),minimum,host);
        }
        alignas(32) float minima[8];
        _mm256_store_ps(minima,minimum);
        float low=*std::min_element(minima,minima+8);
        auto admit=_mm256_set1_ps(policy.relative*low+policy.min_gain);
        auto evict=_mm256_set1_ps(low+.15f);
        int a=0,b=total;
        for(int i=0;i<total;i+=8){
            auto s=_mm256_load_ps(scratch+i);
            auto host=_mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(map+i)));
            unsigned bits=_mm256_movemask_ps(_mm256_blendv_ps(
                _mm256_cmp_ps(s,evict,_CMP_LE_OQ),_mm256_cmp_ps(s,admit,_CMP_GT_OQ),host));
            while(bits){
                int j=i+__builtin_ctz(bits);
                if(map[j]<0)candidates[a++]={j,-scratch[j]};
                else candidates[--b]={j,scratch[j]};
                bits&=bits-1;
            }
        }
        if(!a)return 0;
        if(total-b<std::min(policy.limit,a)){
            for(int i=0;i<total;i+=8){
                auto s=_mm256_load_ps(scratch+i);
                auto host=_mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(map+i)));
                unsigned bits=~_mm256_movemask_ps(host)&_mm256_movemask_ps(_mm256_cmp_ps(s,evict,_CMP_GT_OQ));
                while(bits){
                    int j=i+__builtin_ctz(bits);
                    candidates[--b]={j,scratch[j]};bits&=bits-1;
                }
            }
        }
        return choose(a,b,plan);
    }

    int choose(int a,int b,Move* plan){
        auto best=[](const Candidate& x,const Candidate& y){
            return x.score<y.score || (x.score==y.score && x.id<y.id);
        };
        auto p=candidates.begin();
        int count=std::min({policy.limit,a,total-b});
        std::partial_sort(p,p+count,p+a,best);
        std::partial_sort(p+b,p+b+count,p+total,best);
        for(int i=0;i<count;i++){
            auto promote=p[i],demote=p[b+i];
            if(-promote.score<=policy.relative*demote.score+policy.min_gain)return i;
            plan[i]={promote.id,demote.id};
        }
        return count;
    }
};
}

