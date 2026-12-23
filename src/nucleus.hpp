#pragma once
#include "sample_blocks.hpp"
#include <bit>

namespace flash::sampled {
// The normalizer determines where top-p cuts the sorted distribution.
// Once that boundary is known, the draw uses only the retained masses.
// Return -1 to use the full scalar sampler with the same draw on any
// ambiguous boundary or a distribution broader than this small buffer.
inline int nucleus(const float* left,const float* right,int peak,float temp,float p,double draw){
    // A cutoff inside the full-sum error interval will almost always
    // need the scalar calculation. Skip the extra scan in that case.
    if(!(temp>=.125f && temp<=2.f && p>0 && p<.99995f) ||
       (_mm_getcsr()&_MM_ROUND_MASK)!=_MM_ROUND_NEAREST)return -1;
    const float high=peak<side?left[peak]:right[peak-side];
    double scratch[blocks];
    const double z=temp==1?scan8<true>(left,right,high,temp,scratch)
                          :scan8<false>(left,right,high,temp,scratch);
    // Use the same error budget as locate(). Multiplying by p <= 1
    // cannot expand the bound. A total below two rules out tied peaks.
    const double eps=4.e-5*z,target=p*z;
    if(z+eps<2 && target+eps<1)return peak;

    struct Entry {double weight;int id;};
    constexpr int limit=512;
    Entry items[limit];
    // Two inexpensive screens for concentrated distributions. These
    // thresholds affect only how often the optimization can be used.
    for(float depth:{6.f,9.f}){
        const float edge=high-depth*temp;
        auto cutoff=_mm256_set1_ps(edge);
        int count=0;
        for(int base:{0,side}){
            const float* data=base?right:left;
            for(int i=0;i<side;i+=8){
                auto scores=_mm256_loadu_ps(data+i);
                unsigned mask=_mm256_movemask_ps(_mm256_cmp_ps(scores,cutoff,_CMP_GE_OQ));
                while(mask){
                    int k=i+std::countr_zero(mask);
                    if(count==limit)return -1;
                    items[count++]={std::exp((double(data[k])-high)/temp),base+k};
                    mask&=mask-1;
                }
            }
        }
        std::sort(items,items+count,[](const Entry& a,const Entry& b){
            return a.weight==b.weight?a.id<b.id:a.weight>b.weight;
        });
        // No omitted score may tie the last retained token, including
        // cases where distinct logits round to the same exponential.
        const double bound=std::exp((double(edge)-high)/temp)*(1.+1.e-10);
        double sum=0;
        for(int j=0;j<count;j++){
            sum+=items[j].weight;
            if(sum<target-eps)continue;
            if(sum<=target+eps)return -1;
            if(items[j].weight<=bound)break;
            // All earlier partial sums were strictly below the lower
            // bound. This exact sorted prefix crosses the upper bound.
            double u=draw*sum;
            for(int i=0;i<=j;i++)if((u-=items[i].weight)<0)return items[i].id;
            return items[j].id;
        }
    }
    return -1;
}
}
