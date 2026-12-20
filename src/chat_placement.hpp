#pragma once
#include "movement.hpp"
namespace flash {
// Change placement only inside the just-completed layer. A new upload
// and download use spare slots. The next layer uses a disjoint set of
// experts, even if a copy is still in flight when its attention starts.
struct ChatPlacement {
    int layer, limit;
    float score[experts]{};
    template<class Loc>int select(const Loc& slots,Move* plan){
        int cold[experts],hot[experts],m=0,n=0;
        int off=layer*experts;
        for(int i=0;i<experts;i++){
            if(slots[off+i]<0)cold[m++]=i;
            else hot[n++]=i;
        }
        int cap=std::min({limit,m,n});
        auto lower=[&](int i,int j){return score[i]<score[j] || (score[i]==score[j] && i<j);};
        std::partial_sort(cold,cold+cap,cold+m,[&](int i,int j){return lower(j,i);});
        std::partial_sort(hot,hot+cap,hot+n,lower);
        for(int j=0;j<cap;j++){
            if(score[cold[j]]<=score[hot[j]])return j;
            plan[j]={off+cold[j],off+hot[j]};
        }
        return cap;
    }
};
inline void warm_chat(Dynamic& source,int l,int n,const ds::Selection* choice){
    if(!source.active || !source.transfers || source.record.capacity() || n<2048)return;
    ChatPlacement plan{l,source.transfers->capacity()};
    // Give the final sixteen user and role tokens four times the total
    // weight of the prompt history. Use every actual routed selection.
    for(int t=0;t<n;t++){
        float v=.25f/n+(t>=n-16?1.f/16:0.f);
        for(int i:choice[t].id)plan.score[i]+=v;
    }
    source.transfers->advance(plan);
}
}
