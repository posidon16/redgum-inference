#pragma once
#include "expert.hpp"
namespace flash {
namespace twins {
// The two inputs are independent. Keep the normal 4x8 FP32 accumulators
// per output. Decode each common MXFP4 coefficient only once.
static_assert(mx::packed && mx::Active::scales==16);
inline void apply(__m256& a,__m256& b,__m256i bits,__m256 factor,
                  const float* x,const float* y){
    auto idx=_mm256_and_si256(bits,_mm256_set1_epi8(15));
    auto hi=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,63,64,64,64,64,65,65,0,-65,-64,-64,-64,-64,-63,-63)),idx);
    auto lo=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,-128,0,64,-128,-64,0,64,0,-128,0,64,-128,-64,0,64)),idx);
    auto l=_mm256_unpacklo_epi8(lo,hi),h=_mm256_unpackhi_epi8(lo,hi);
    auto z=_mm256_setzero_si256();
    __m256i q[]={_mm256_unpacklo_epi16(z,l),_mm256_unpackhi_epi16(z,l),
                 _mm256_unpacklo_epi16(z,h),_mm256_unpackhi_epi16(z,h)};
    #pragma clang loop unroll(full)
    for(int i=0;i<4;i++){
        auto v=_mm256_mul_ps(factor,_mm256_castsi256_ps(q[i]));
        a=_mm256_fmadd_ps(v,_mm256_load_ps(x+32*i),a);
        b=_mm256_fmadd_ps(v,_mm256_load_ps(y+32*i),b);
    }
}
struct Result {u16 a,b;};
template<int K> inline Result project(const u8* p,const Input<K>& x,const Input<K>& y){
    __m256 a[4]={},b[4]={};
    for(int k=0;k<K/1024;k++,p+=mx::Active::tile){
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            auto scales=_mm_loadl_epi64((const __m128i*)(p+8*(j%2)));
            if(j>=2)scales=_mm_srli_epi16(scales,4);
            auto lo=_mm_and_si128(scales,_mm_set1_epi8(15));
            auto factor=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(
                _mm256_cvtepu8_epi32(lo),_mm256_set1_epi32(111)),23));
            for(int g=0;g<4;g++){
                auto bits=_mm256_loadu_si256((const __m256i*)(p+16+128*g+32*j));
                auto off=1024*k+256*g+8*j;
                apply(a[j],b[j],bits,factor,x.values+off,y.values+off);
                apply(a[j],b[j],_mm256_srli_epi16(bits,4),factor,x.values+off+128,y.values+off+128);
            }
        }
    }
    if constexpr(K==mid){
        auto scale=exponent(_mm_loadu_si32(p));
        for(int g=0;g<4;g++){
            auto bits=_mm256_zextsi128_si256(_mm_loadu_si128((const __m128i*)(p+4+16*g)));
            auto off=1024+256*g;
            apply(a[0],b[0],bits,scale,x.values+off,y.values+off);
            apply(a[0],b[0],_mm256_srli_epi16(bits,4),scale,x.values+off+128,y.values+off+128);
        }
    }
    return {bf(reduce(a)),bf(reduce(b))};
}
} // namespace twins
} // namespace flash
