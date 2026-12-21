#pragma once
#include <immintrin.h>
#include <cmath>
#include <algorithm>
namespace flash::sampled {
// For a top-p of one, locate the CDF interval in blocks. Never change
// the generator sequence. If a boundary is too close, redo the draw
// with the original scalar walk using the same uniform variate.
inline __m256d mass4(__m128 logits,__m256d high,__m256d scale){
    // Reduce x to k log(2) + r. All inputs are finite scores at or
    // below the checked maximum. Clamping ensures -69 <= k <= 0.
    auto x=_mm256_mul_pd(_mm256_sub_pd(_mm256_cvtps_pd(logits),high),scale);
    x=_mm256_max_pd(x,_mm256_set1_pd(-48.));
    auto k=_mm256_round_pd(_mm256_mul_pd(x,_mm256_set1_pd(0x1.71547652b82fep0)),
                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r=_mm256_fnmadd_pd(k,_mm256_set1_pd(0x1.62e42fefa39efp-1),x);
    // Adding 1.5 * 2^52 puts the integer k+1023 in the low bits of
    // the significand. Move them into the double exponent field.
    auto bits=_mm256_castpd_si256(_mm256_add_pd(k,_mm256_set1_pd(0x1.8p52 + 1023.0)));
    auto pow2=_mm256_castsi256_pd(_mm256_slli_epi64(bits,52));
    auto r2=_mm256_mul_pd(r,r);
    auto r4=_mm256_mul_pd(r2,r2);
    auto a=_mm256_fmadd_pd(r,_mm256_set1_pd(1./6.),_mm256_set1_pd(.5));
    auto b=_mm256_fmadd_pd(r,_mm256_set1_pd(1./120.),_mm256_set1_pd(1./24.));
    auto c=_mm256_fmadd_pd(r,_mm256_set1_pd(1./5040.),_mm256_set1_pd(1./720.));
    auto lo=_mm256_fmadd_pd(a,r2,_mm256_add_pd(r,_mm256_set1_pd(1.)));
    auto hi=_mm256_fmadd_pd(c,r2,b);
    return _mm256_mul_pd(pow2,_mm256_fmadd_pd(hi,r4,lo));
}
// Return -1 whenever the error interval touches a possible boundary.
inline int locate(const float* left,const float* right,int peak,float temperature,double draw){
    constexpr int side=64640,block=128,n=2*side;
    static_assert(side%block==0);
    const double maxlog=peak<side?left[peak]:right[peak-side];
    auto high=_mm256_set1_pd(maxlog),scale=_mm256_set1_pd(1./temperature);
    double sums[n/block],z=0;
    int index=0;
    for(auto base:{left,right})for(int i=0;i<side;i+=block){
        __m256d a=_mm256_setzero_pd(),b=a,c=a,d=a;
        for(int j=i;j<i+block;j+=16){
            a=_mm256_add_pd(a,mass4(_mm_loadu_ps(base+j),high,scale));
            b=_mm256_add_pd(b,mass4(_mm_loadu_ps(base+j+4),high,scale));
            c=_mm256_add_pd(c,mass4(_mm_loadu_ps(base+j+8),high,scale));
            d=_mm256_add_pd(d,mass4(_mm_loadu_ps(base+j+12),high,scale));
        }
        auto m=_mm256_add_pd(_mm256_add_pd(a,b),_mm256_add_pd(c,d));
        auto h=_mm_add_pd(_mm256_castpd256_pd128(m),_mm256_extractf128_pd(m,1));
        z+=_mm_cvtsd_f64(_mm_add_sd(h,_mm_unpackhi_pd(h,h)));
        sums[index++]=z;
    }
    auto q=draw*z;
    int j=int(std::lower_bound(sums,sums+index,q)-sums);
    if(j>=index)return -1;
    double u=q-(j?sums[j-1]:0);
    // exp(r) over |r|<=log(2)/2 has relative Taylor remainder
    // <= 2*(.347^8)/8! < 1.06e-8. Clamping the negative tail
    // adds < 2e-16 absolute mass. A normalized row contains a 1.
    // Prefix error and draw * total error each cost at most this
    // relative bound times z. For ordered double sums or subtraction
    // the per-walk error is bounded by n * 2^-53 / (1 - n * 2^-53)
    // times the mass (< 1.5e-11 * z). Leave ample room for exp, range
    // reduction, and rounding. Use the same uniform draw on fallback.
    const double guard=2e-7*z;
    if(u<=guard)return -1;
    int from=j*block;
    const float* data=from<side?left+from:right+(from-side);
    for(int i=0;i<block;i++){
        u-=std::exp((double(data[i])-maxlog)/temperature);
        if(u < -guard)return from+i;
        if(u<=guard)return -1;
    }
    return -1;
}
}
