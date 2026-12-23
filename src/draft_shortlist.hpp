#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

namespace flash {
// Per-request proposal history. Only DSpark uses these rows. Verification
// and sampling still read all 129,280 scores at their original precision.
template<int Rows> class DraftShortlist {
    static constexpr int half=64640;
    static_assert(Rows>0 && Rows<=half && Rows%128==0);
    std::vector<float> history,scratch;
    std::vector<int> ids;
    int samples=0,refreshed=0,pending=0;
    uint64_t epoch=0,ticket=0;
    static float sum(__m256 v){
        auto a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        auto x=_mm_add_ps(a,_mm_movehl_ps(a,a));
        return _mm_cvtss_f32(_mm_add_ss(x,_mm_shuffle_ps(x,x,1)));
    }
    // Normalize each observation before retaining a slowly decaying peak.
    // One hot candidate should still be eligible after a number of steps.
    bool observe(const float* a,const float* b){
        __m256 acc=_mm256_setzero_ps(),sq=acc;
        for(auto src:{a,b})for(int i=0;i<half;i+=8){
            auto v=_mm256_loadu_ps(src+i);
            acc=_mm256_add_ps(acc,v);
            sq=_mm256_fmadd_ps(v,v,sq);
        }
        float mean=sum(acc)/(2*half),mean2=sum(sq)/(2*half);
        if(!std::isfinite(mean) || !std::isfinite(mean2))return false;
        float scale=1/std::sqrt(std::max(1.e-8f,mean2-mean*mean));
        auto factor=_mm256_set1_ps(scale),offset=_mm256_set1_ps(-mean*scale);
        if(history.empty())history.assign(2*half,-1e10f);
        for(int r=0;r<2;r++){
            float* dest=history.data()+r*half;
            const float* src=r?b:a;
            for(int i=0;i<half;i+=8){
                auto v=_mm256_fmadd_ps(_mm256_loadu_ps(src+i),factor,offset);
                auto old=_mm256_sub_ps(_mm256_loadu_ps(dest+i),_mm256_set1_ps(.003f));
                _mm256_storeu_ps(dest+i,_mm256_max_ps(old,v));
            }
        }
        ++samples;
        return true;
    }
    // Use a small histogram to find the bucket containing the last
    // qualifying score. Compare actual scores inside that bucket, then
    // gather in token order, preferring the smaller ID for ties.
    void select(const float* src,int* out,int base){
        constexpr int bins=1024;
        auto bucket=[](__m256 v){
            auto x=_mm256_fmadd_ps(v,_mm256_set1_ps(32.f),_mm256_set1_ps(256.f));
            return _mm256_max_ps(_mm256_setzero_ps(),_mm256_min_ps(_mm256_set1_ps(1023.f),x));
        };
        std::array<int,bins> hist{};
        for(int i=0;i<half;i+=8){
            auto v=bucket(_mm256_loadu_ps(src+i));
            alignas(32) int keys[8];
            _mm256_store_si256((__m256i*)keys,_mm256_cvttps_epi32(v));
            for(int k:keys)++hist[k];
        }
        int nth=Rows,bin=bins-1;
        while(bin>0 && nth>hist[bin])nth-=hist[bin--];
        int used=0;
        for(int i=0;i<half;i+=8){
            auto v=bucket(_mm256_loadu_ps(src+i));
            unsigned m=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_floor_ps(v),_mm256_set1_ps(bin),_CMP_EQ_OQ));
            for(;m;m&=m-1)scratch[used++]=src[i+__builtin_ctz(m)];
        }
        if(used<nth)throw std::logic_error("draft shortlist bucket");
        auto first=scratch.data();
        std::nth_element(first,first+nth-1,first+used,std::greater<float>());
        float limit=first[nth-1];
        int ties=nth-int(std::count_if(first,first+used,[&](float v){return v>limit;}));
        auto cut=_mm256_set1_ps(limit);
        used=0;
        for(int i=0;i<half;i+=8){
            auto v=_mm256_loadu_ps(src+i);
            unsigned m=_mm256_movemask_ps(_mm256_cmp_ps(v,cut,_CMP_GT_OQ));
            unsigned eq=_mm256_movemask_ps(_mm256_cmp_ps(v,cut,_CMP_EQ_OQ));
            while(eq && ties>0){m|=eq&-eq;eq&=eq-1;--ties;}
            if(used+__builtin_popcount(m)>Rows)throw std::logic_error("draft shortlist overflow");
            for(;m;m&=m-1)out[used++]=base+i+__builtin_ctz(m);
        }
        if(used!=Rows || ties)throw std::logic_error("draft shortlist size");
    }
public:
    // Record only committed rows. Never retain a pointer to verification
    // scratch. An intervening request or packed step invalidates the data.
    void record(uint64_t generation,int count){
        epoch=generation;
        pending=count;
    }
    template<class Block> bool prepare(Block& block){
        if(epoch==block.score_epoch){
            for(int i=0;i<pending;i++)if(!observe(block.logits(0,i),block.logits(1,i))){
                pending=0;
                return false;
            }
        }
        pending=0;
        if(samples<16)return false;
        if(!ids.empty() && samples-refreshed<32)return true;
        ids.resize(2*Rows);
        scratch.resize(half);
        for(int r=0;r<2;r++)select(history.data()+r*half,ids.data()+r*Rows,r*half);
        refreshed=samples;
        ticket=0;
        return true;
    }
    // A single device buffer serves all requests. Reinstall the list
    // after either a refresh or a different request's upload.
    bool stage(int* buffer,uint64_t& current){
        if(ids.empty() || (ticket && current==ticket))return false;
        std::copy(ids.begin(),ids.end(),buffer);
        ticket=++current;
        return true;
    }
};
}
