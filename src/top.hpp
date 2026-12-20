#pragma once
#include <immintrin.h>
#include <stdexcept>
#include <cmath>
namespace flash {
// Both ranks return all logits, including for stochastic decoding.
// Check every lane before locating the first maximum in token order.
inline int top_id(const float* left,const float* right){
    constexpr int n=64640;
    __m256 bad=_mm256_setzero_ps();
    __m256 hi[4];
    for(auto& x:hi)x=_mm256_set1_ps(-INFINITY);
    for(const float* p:{left,right}){
        for(int i=0;i<n;i+=32){
            #pragma clang loop unroll(full)
            for(int j=0;j<4;j++){
                __m256 v=_mm256_loadu_ps(p+i+8*j);
                hi[j]=_mm256_max_ps(hi[j],v);
                auto mag=_mm256_andnot_ps(_mm256_set1_ps(-0.f),v);
                bad=_mm256_or_ps(bad,_mm256_cmp_ps(mag,_mm256_set1_ps(INFINITY),_CMP_NLT_UQ));
            }
        }
    }
    if(_mm256_movemask_ps(bad))throw std::runtime_error("nonfinite logit");
    __m256 v=_mm256_max_ps(_mm256_max_ps(hi[0],hi[1]),_mm256_max_ps(hi[2],hi[3]));
    v=_mm256_max_ps(v,_mm256_permute2f128_ps(v,v,1));
    v=_mm256_max_ps(v,_mm256_permute_ps(v,0x4e));
    v=_mm256_max_ps(v,_mm256_permute_ps(v,0xb1));
    for(int r=0;r<2;r++){
        auto p=r?right:left;
        for(int i=0;i<n;i+=8){
            unsigned mask=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p+i),v,_CMP_EQ_OQ));
            if(mask)return r*n+i+__builtin_ctz(mask);
        }
    }
    throw std::runtime_error("empty logits");
}
}
