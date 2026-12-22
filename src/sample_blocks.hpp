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
// For narrow distributions, estimate blocks eight lanes at a time.
// A candidate is used only if its distance from either edge exceeds
// the error budget below. Never return an approximate sampled token.
template<bool One>
inline __m256 mass8(__m256 v,__m256 hi,__m256 factor){
    __m256 d=_mm256_sub_ps(v,hi);
    if constexpr(!One)d=_mm256_mul_ps(d,factor);
    auto x=_mm256_max_ps(d,_mm256_set1_ps(-48.f));
    // The rounding constant includes the bias of a binary32 exponent.
    const auto bias=_mm256_set1_ps(0x1.8p23f+127.f);
    auto q=_mm256_fmadd_ps(x,_mm256_set1_ps(0x1.715476p0f),bias);
    auto r=_mm256_fnmadd_ps(_mm256_sub_ps(q,bias),_mm256_set1_ps(0x1.62e43p-1f),x);
    auto e=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(q),23));
    auto r2=_mm256_mul_ps(r,r);
    auto l=_mm256_fmadd_ps(r,_mm256_set1_ps(1.f/6.f),_mm256_set1_ps(.5f));
    auto h=_mm256_fmadd_ps(r,_mm256_set1_ps(1.f/120.f),_mm256_set1_ps(1.f/24.f));
    h=_mm256_fmadd_ps(r2,_mm256_set1_ps(1.f/720.f),h);
    auto p=_mm256_fmadd_ps(l,r2,_mm256_add_ps(_mm256_set1_ps(1.f),r));
    return _mm256_mul_ps(e,_mm256_fmadd_ps(h,_mm256_mul_ps(r2,r2),p));
}
inline float totals8(__m256 m){
    auto h=_mm_add_ps(_mm256_castps256_ps128(m),_mm256_extractf128_ps(m,1));
    auto s=_mm_add_ps(h,_mm_movehl_ps(h,h));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,1)));
}

inline constexpr int side=64640,block=128,blocks=side*2/block;
static_assert(side%block==0);

template<bool One>
inline double scan8(const float* left,const float* right,float maxlog,float temp,double* sums){
    const auto high=_mm256_set1_ps(maxlog),factor=_mm256_set1_ps(1.f/temp);
    double z=0;
    int index=0;
    for(auto base:{left,right})for(int i=0;i<side;i+=block){
        __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;
        for(int j=i;j<i+block;j+=32){
            a=_mm256_add_ps(a,mass8<One>(_mm256_loadu_ps(base+j),high,factor));
            b=_mm256_add_ps(b,mass8<One>(_mm256_loadu_ps(base+j+8),high,factor));
            c=_mm256_add_ps(c,mass8<One>(_mm256_loadu_ps(base+j+16),high,factor));
            d=_mm256_add_ps(d,mass8<One>(_mm256_loadu_ps(base+j+24),high,factor));
        }
        z+=totals8(_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)));
        sums[index++]=z;
    }
    return z;
}

inline double scan4(const float* left,const float* right,double maxlog,float temperature,double* sums){
    auto high=_mm256_set1_pd(maxlog),scale=_mm256_set1_pd(1./temperature);
    double z=0;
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
    return z;
}

// Treat a draw near either edge as inconclusive. Within a selected
// block, use the very same exponential and token order as scalar sampling.
inline int interval(const float* left,const float* right,double maxlog,float temperature,
                    double draw,const double* sums,double z,double guard){
    auto q=draw*z;
    int j=int(std::lower_bound(sums,sums+blocks,q)-sums);
    if(j>=blocks)return -1;
    double u=q-(j?sums[j-1]:0);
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

// Caller provides finite scores and the exact peak. Return -1 to request
// the scalar walk on the original uniform variate. Both scans preserve
// the error margin through the final per-token comparison.
inline int locate(const float* left,const float* right,int peak,float temperature,double draw){
    if((_mm_getcsr()&_MM_ROUND_MASK)!=_MM_ROUND_NEAREST)return -1;
    const float maxlog=peak<side?left[peak]:right[peak-side];
    double sums[blocks];
    if(temperature>=.125f && temperature<=2.f){
        double z=temperature==1.f?scan8<true>(left,right,maxlog,temperature,sums)
                                 :scan8<false>(left,right,maxlog,temperature,sums);
        // For x in [-48,0] the subtraction, reciprocal and product
        // perturb x by less than 9e-6. After FMA range reduction with
        // |k|<=69, the extra residual error is <2e-7 and |r|<.347.
        // The relative Taylor tail is < 2 * .347^7 / 7! (<2.5e-7).
        // Allow 4e-6 for polynomial rounding and the positive reduction
        // tree, then charge the bound twice for the CDF and draw*z.
        // Clamping adds at most 129280 * exp(-48) < 2e-16 absolute
        // mass. There is at least one unit term. Double errors are
        // smaller than the slack by several orders of magnitude.
        int token=interval(left,right,maxlog,temperature,draw,sums,z,4e-5*z);
        if(token>=0)return token;
    }
    double z=scan4(left,right,maxlog,temperature,sums);
    // Relative Taylor remainder <= 2 * .347^8 / 8! < 1.06e-8.
    // For ordered double sums and subtraction, the per-walk error is
    // bounded by n * 2^-53 / (1 - n * 2^-53) times the mass (<1.5e-11*z).
    return interval(left,right,maxlog,temperature,draw,sums,z,2e-7*z);
}
}
