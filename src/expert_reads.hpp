#pragma once
#include "model.hpp"
#include "mx_layout.h"
#include <algorithm>
#include <limits>
#include <cmath>

namespace flash {
// A prediction can only select immutable CPU memory to read. The actual
// router and placement snapshot still determine every executed assignment.
struct ExpertReads {
    static constexpr int max_rows=4;
    static constexpr int limit=max_rows*chosen;
    const u8* weights[2][limit]{};
    int count=0;

    template<class Source,class Cache>
    void select(const Source& source,const Cache& cache,int layer,int n,const float* scores){
        count=0;
        require(n>=2 && n<=max_rows && layer>=0 && layer<layers,"expert hint shape");
        struct Entry {int id=0,hits=0;float margin=0;};
        Entry list[limit]{};
        int size=0,misses=0,ready=source.available();
        // Keep one runner-up for an estimate of how secure each choice is.
        for(int row=0;row<n;row++){
            auto v=scores+row*experts;
            int order[chosen+1]{};
            float top[chosen+1];
            std::fill_n(top,chosen+1,-std::numeric_limits<float>::infinity());
            for(int k=0;k<experts;k++){
                if(!(v[k]>top[chosen]))continue;
                int j=chosen;
                for(;j && v[k]>top[j-1];--j){
                    top[j]=top[j-1];order[j]=order[j-1];
                }
                top[j]=v[k];order[j]=k;
            }
            if(!std::isfinite(top[chosen]))continue;
            for(int k=0;k<chosen;k++){
                int id=experts*layer+order[k];
                if(source.loc[id]>=0 || cache.present(id) ||
                   (ready && source.transfers->extra_slot(id,ready)>=0))continue;
                int j=0;
                while(j<size && list[j].id!=id)j++;
                if(j==size)list[size++].id=id;
                ++list[j].hits;
                ++misses;
                list[j].margin=std::max(list[j].margin,top[k]-top[chosen]);
            }
        }
        if(misses<2)return;
        // Avoid reading the weights most likely to move to a GPU.
        // Match the ordinary four- and six-assignment upload policy.
        for(int minimum:{4,6}){
            if(misses<minimum)break;
            int best=-1;
            for(int i=0;i<size;i++){
                if(!list[i].hits)continue;
                if(best<0 || list[i].hits>list[best].hits ||
                   (list[i].hits==list[best].hits &&
                    source.heat.priority(list[i].id)>source.heat.priority(list[best].id)))best=i;
            }
            if(best<0)break;
            misses-=list[best].hits;
            list[best].hits=0;
        }
        for(int i=0;i<size;i++){
            if(!list[i].hits || !(list[i].margin>=0.08))continue;
            int slot=~source.loc[list[i].id];
            for(int r=0;r<2;r++)
                weights[r][count]=source.pool[r].base+size_t(slot)*mx::Active::unit;
            ++count;
        }
    }
};
}
