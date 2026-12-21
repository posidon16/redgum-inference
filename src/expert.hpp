#pragma once
#include "model.hpp"
#include "mx_layout.h"
#include <immintrin.h>
#include <cmath>
#include <algorithm>

namespace flash {
inline float expand(u16 x){return std::bit_cast<float>(u32(x)<<16);}
inline u16 bf(float x){
    u32 u=std::bit_cast<u32>(x);
    return (u+0x7fff+((u>>16)&1))>>16;
}
inline u8 nibble(const u8* p,int k){return (p[k/2]>>(4*(k&1)))&15;}

// A rank owns 1152 of 2304 channels. The two gate and up slices
// are nonadjacent on disk, while down is split inside every row.
struct View {const u8* q;const u8* e;};
inline View row(const auto& d,int rank,int op,int r){
    if(op==2){
        int k=r*2*mid+rank*mid;
        return {d.down.codes.data()+k/2,d.down.scales.data()+k/32};
    }
    int k=((2*op+rank)*mid+r)*hidden;
    return {d.gu.codes.data()+k/2,d.gu.scales.data()+k/32};
}

// One 32-byte load contains eight blocks' next eight coefficients.
// Each half-register holds four blocks x four columns transposed.
// The transposition is done ONCE, during load. Never round an FP4 value.
template<int K,bool packed=mx::packed> void pack(View in,u8* dst){
    constexpr int blocks=K/32;
    for(int first=0;first<blocks;first+=32){
        int n=std::min(32,blocks-first);
        if(packed && n==32){
            __m256i src=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in.e+first));
            auto high=_mm256_and_si256(src,_mm256_set1_epi8(-16));
            if(_mm256_movemask_epi8(_mm256_cmpeq_epi8(high,_mm256_set1_epi8(0x70)))!=-1)
                throw std::runtime_error("MXFP4 scale outside lossless range");
            auto lo=_mm256_and_si256(src,_mm256_set1_epi8(15));
            auto both=_mm_or_si128(_mm256_castsi256_si128(lo),_mm_slli_epi16(_mm256_extracti128_si256(lo,1),4));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),both);
            dst+=16;
        }else{
            memcpy(dst,in.e+first,n);
            dst+=n;
        }
        for(int c=0;c<32;c+=8){
            for(int b=0;b<n;b+=4){
                for(int j=0;j<4;++j)for(int lane=0;lane<4;++lane){
                    int pos=32*(first+b+lane)+c+j;
                    *dst++=nibble(in.q,pos)|(nibble(in.q,pos+4)<<4);
                }
            }
        }
    }
}
template<bool packed=mx::packed> inline void pack_rank(const auto& data,int rank,u8* dst){
    using L=mx::Layout<packed>;
    require(rank==0 || rank==1,"rank");
    for(int op=0;op<2;op++)for(int r=0;r<mid;r++)
        pack<hidden,packed>(row(data,rank,op,r),dst+op*L::matrix+r*L::gate);
    for(int r=0;r<hidden;r++)
        pack<mid,packed>(row(data,rank,2,r),dst+2*L::matrix+r*L::down);
}

// BF16 components with biased exponents 32..214 are integer multiples
// of 2^-102 and smaller than 2^88. Every scaled product is a multiple
// of 2^-118. Even 5120 additions and an extra factor 65536 stay finite.
// Positive powers of two commute with the FP32 rounding of the FMA
// in this range, including signed zero. Do not use on a short tail.
inline bool can_scale(const u16* x,int n){
    auto bad=_mm256_setzero_si256();
    for(int i=0;i<n;i+=16){
        auto v=_mm256_loadu_si256((const __m256i*)(x+i));
        auto mag=_mm256_and_si256(v,_mm256_set1_epi16(0x7fff));
        auto tiny=_mm256_cmpgt_epi16(_mm256_set1_epi16(32*128),mag);
        auto nz=_mm256_cmpgt_epi16(mag,_mm256_setzero_si256());
        auto huge=_mm256_cmpgt_epi16(mag,_mm256_set1_epi16(215*128-1));
        bad=_mm256_or_si256(bad,_mm256_or_si256(huge,_mm256_and_si256(tiny,nz)));
    }
    return _mm256_testz_si256(bad,bad);
}

template<int K> struct alignas(64) Input{
    float values[((K+1023)/1024)*1024];
    bool scaled=false;
    void set(const u16* x){
#if !FLASH_HOST_DOT
        static_assert(K%16==0);
        if constexpr(mx::packed)scaled=can_scale(x,K);
#endif
        for(int b=0;b<K/32;b+=32){
            const int n=std::min(32,K/32-b);
            for(int t=0;t<32;t++){
                float* col=values+32*(b+t);
                for(int j=0;j<n;j++)col[j]=expand(x[32*(b+j)+t]);
                #if FLASH_HOST_DOT == 3
                if(n==32)for(int j=0;j<32;j++)col[j]*=0.25f;
#endif
                if(n==4)std::copy_n(col,4,col+4);
            }
        }
    }
};

inline __m256 exponent(__m128i bytes){
    auto e=_mm256_cvtepu8_epi32(bytes);
    auto normal=_mm256_slli_epi32(_mm256_sub_epi32(e,_mm256_set1_epi32(1)),23);
    auto tiny=_mm256_sllv_epi32(_mm256_set1_epi32(1<<21),e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal,tiny,_mm256_cmpgt_epi32(_mm256_set1_epi32(2),e)));
}

template<bool Unit=false>
inline __m256 four(__m256 acc,__m256i packed,__m256 scale,const float* x){
    auto idx=_mm256_and_si256(packed,_mm256_set1_epi8(15));
    auto high=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,63,64,64,64,64,65,65,0,-65,-64,-64,-64,-64,-63,-63)),idx);
    auto low=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,-128,0,64,-128,-64,0,64,0,-128,0,64,-128,-64,0,64)),idx);
    auto l=_mm256_unpacklo_epi8(low,high),h=_mm256_unpackhi_epi8(low,high);
    auto zero=_mm256_setzero_si256();
    __m256i q[]={_mm256_unpacklo_epi16(zero,l),_mm256_unpackhi_epi16(zero,l),
                  _mm256_unpacklo_epi16(zero,h),_mm256_unpackhi_epi16(zero,h)};
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++){
        auto w=_mm256_castsi256_ps(q[j]);
        if constexpr(!Unit)w=_mm256_mul_ps(scale,w);
        acc=_mm256_fmadd_ps(w,_mm256_load_ps(x+j*32),acc);
    }
    return acc;
}
inline float reduce(__m256* a){
    __m256 v=_mm256_add_ps(_mm256_add_ps(a[0],a[2]),_mm256_add_ps(a[1],a[3]));
    __m128 q=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    q=_mm_add_ps(q,_mm_movehl_ps(q,q));
    return _mm_cvtss_f32(_mm_add_ss(q,_mm_shuffle_ps(q,q,1)));
}
#if FLASH_HOST_DOT
static_assert(mx::packed);
#include "host_expand.inc"
#endif
inline void block32(__m256* a,const u8* p,const float* xbase){
#if FLASH_HOST_DOT == 3
        __m256i factor[4];
#else
        __m256 factor[4];
#endif
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            auto scales=_mm_loadl_epi64((const __m128i*)(p+8*(mx::packed?(j&1):j)));
            if constexpr(mx::packed){
                if(j>=2)scales=_mm_srli_epi16(scales,4);
#if FLASH_HOST_DOT
                auto lo=_mm_and_si128(scales,_mm_set1_epi8(15));
#if FLASH_HOST_DOT == 3
                factor[j]=compact_decrement(lo);
#else
                factor[j]=compact_exponent(lo);
#endif
#else
                scales=_mm_or_si128(_mm_set1_epi8(112),_mm_and_si128(scales,_mm_set1_epi8(15)));
#endif
            }
#if !FLASH_HOST_DOT
            factor[j]=exponent(scales);
#endif
        }
        for(int g=0;g<4;g++){
            #pragma clang loop unroll(full)
            for(int j=0;j<4;j++){
                auto bytes=_mm256_loadu_si256((const __m256i*)(p+mx::Active::scales+128*g+32*j));
                auto x=xbase+256*g+8*j;
#if FLASH_HOST_DOT >= 2
                a[j]=half_four<FLASH_HOST_DOT==3>(a[j],bytes,factor[j],x);
                a[j]=half_four<FLASH_HOST_DOT==3>(a[j],_mm256_srli_epi16(bytes,4),factor[j],x+128);
#else
                a[j]=four(a[j],bytes,factor[j],x);
                a[j]=four(a[j],_mm256_srli_epi16(bytes,4),factor[j],x+128);
#endif
            }
        }
    }
// Each lane uses one power of two for 32 coefficients. Express the
// incoming sum in that scale, keep the original 32 FMAs in order and
// restore the scale only once. The guard in Input covers both operations.
template<bool First> inline void scaled_tile(__m256* __restrict__ a,const u8* __restrict__ p,
                                             const float* __restrict__ xbase){
    __m256 factor[4];
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++){
        auto scales=_mm_loadl_epi64((const __m128i*)(p+8*(j&1)));
        if(j>=2)scales=_mm_srli_epi16(scales,4);
        auto lo=_mm_and_si128(scales,_mm_set1_epi8(15));
        auto q=_mm256_cvtepu8_epi32(lo);
        auto e=_mm256_slli_epi32(_mm256_add_epi32(q,_mm256_set1_epi32(111)),23);
        factor[j]=_mm256_castsi256_ps(e);
        if constexpr(!First){
            auto inv=_mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(254<<23),e));
            a[j]=_mm256_mul_ps(a[j],inv);
        }
    }
    for(int g=0;g<4;g++){
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            auto v=_mm256_loadu_si256((const __m256i*)(p+mx::Active::scales+128*g+32*j));
            auto x=xbase+256*g+8*j;
            a[j]=four<true>(a[j],v,{},x);
            a[j]=four<true>(a[j],_mm256_srli_epi16(v,4),{},x+128);
        }
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++)a[j]=_mm256_mul_ps(a[j],factor[j]);
}
template<int K> inline float dot(const u8* p,const Input<K>& in){
    static_assert(K==hidden || K==mid);
    __m256 a[4]={};
    if(in.scaled){
        scaled_tile<true>(a,p,in.values);
        p+=mx::Active::tile;
        for(int b=1;b<K/1024;b++,p+=mx::Active::tile)scaled_tile<false>(a,p,in.values+1024*b);
    }else{
        for(int b=0;b<K/1024;b++,p+=mx::Active::tile)block32(a,p,in.values+1024*b);
    }
    if constexpr(K==mid){
        auto scale=exponent(_mm_loadu_si32(p));
        for(int g=0;g<4;g++){
            auto bytes=_mm256_zextsi128_si256(_mm_loadu_si128((const __m128i*)(p+4+16*g)));
            auto x=in.values+1024+256*g;
            a[0]=four(a[0],bytes,scale,x);
            a[0]=four(a[0],_mm256_srli_epi16(bytes,4),scale,x+128);
        }
    }
    return reduce(a);
}
inline u16 activate(u16 g,u16 u,const float* lut){
    return bf(lut[g]*std::clamp(expand(u),-10.f,10.f));
}
inline void gate_up(const u8* w,const Input<hidden>& x,const float* lut,u16* y,int start,int end){
    for(int r=start;r<end;++r){
        auto ptr=w+r*mx::Active::gate;
        y[r]=activate(bf(dot(ptr,x)),bf(dot(ptr+mx::Active::matrix,x)),lut);
    }
}
// Four extra blocks at the end of a 1152-wide row. Complete both
// adjacent rows with one AVX2 accumulation in the two 128-bit halves.
inline void down_pair(const u8* p,const Input<mid>& in,u16* y){
    __m256 a[4]={},b[4]={};
    const int rb=mx::Active::down;
    if(in.scaled){
        scaled_tile<true>(a,p,in.values);
        scaled_tile<true>(b,p+rb,in.values);
    }else{
        block32(a,p,in.values);
        block32(b,p+rb,in.values);
    }
    auto both=_mm256_permute2f128_ps(a[0],b[0],0x20);
    p+=mx::Active::tile;
    auto scales=exponent(_mm_unpacklo_epi32(_mm_loadu_si32(p),_mm_loadu_si32(p+rb)));
    for(int g=0;g<4;g++){
        const u8* q=p+4+g*16;
        auto bytes=_mm256_set_m128i(_mm_loadu_si128((const __m128i*)(q+rb)),_mm_loadu_si128((const __m128i*)q));
        auto x=in.values+1024+256*g;
        both=four(both,bytes,scales,x);
        both=four(both,_mm256_srli_epi16(bytes,4),scales,x+128);
    }
    a[0]=_mm256_blend_ps(a[0],both,15);
    b[0]=_mm256_permute2f128_ps(both,b[0],0x31);
    y[0]=bf(reduce(a));y[1]=bf(reduce(b));
}
inline void down(const u8* w,const Input<mid>& x,u16* y,int start,int end){
    constexpr int rb=mx::Active::down;
    int r=start;
    for(;r+1<end;r+=2)down_pair(w+r*rb,x,y+r);
    if(r<end)y[r]=bf(dot(w+r*rb,x));
}
}
