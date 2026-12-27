#pragma once
#include <algorithm>

namespace flash {
// Select complete 64-query tiles on one rank. Only queries past the
// first 512 compressed positions read from the selected-index buffer.
struct IndexSplit {
    int begin,end,copy_begin;
    static constexpr IndexSplit slice(int start,int n,int layer,int rank){
        int mid=64*((n+64)/128);
        int begin=rank?mid:0,end=rank?n:mid;
        int ratio=layer<20?2:1;
        return {begin,end,std::clamp(513*ratio-start-1,begin,end)};
    }
};
}
