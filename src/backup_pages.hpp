#pragma once
#include "model.hpp"
#include <algorithm>
#include <sys/mman.h>

namespace flash {
// The last attention group reads query before OB writes partial. One
// expert can consume at most one row per input, so its gather and scatter
// need only the first hidden*n elements after attention.
template<class Prompt> inline void reuse_prompt_query(Prompt& p,size_t n){
    static_assert(sizeof(float)==2*sizeof(u16));
    static_assert(3*hidden+2*experts<=16384 && hidden%2==0);
    p.partial=p.query+hidden*n;
    p.peer=p.partial+hidden*n;
    p.score=reinterpret_cast<float*>(p.peer+hidden*n);
}

// Publish a new prefix only after the corresponding read has succeeded.
// The reusable I/O buffer beyond room must never become part of it.
template<class Read> inline void fill_draft_prefix(size_t& retained,size_t& written,
        size_t end,size_t batch,Read read){
    require(batch>0,"empty draft read");
    while(retained<end){
        size_t len=std::min(end-retained,batch);
        read(retained,len);
        retained+=len;
        written=std::max(written,retained);
    }
}

// Both GPUs draw on the same host budget. Leave a read buffer on
// each rank immediately beyond the retained prefix. The ordinary
// residency check still validates the actual charge before use.
inline size_t draft_room_limit(size_t available,size_t paid,size_t chunk){
    constexpr size_t guard=14ull<<30;
    require(chunk>0,"draft chunk size");
    size_t grant=available>guard?(available-guard)/2:0;
    size_t chunks=(std::min(paid,55*chunk)+grant)/chunk;
    return chunks?std::min<size_t>(54,chunks-1)*chunk:0;
}

// Anonymous memory used for a retained prompt backup. Only give credit
// for pages both written on a previous successful save and still resident.
// Uncertainty about residency must not weaken the reserve.
inline size_t additional_backup_bytes(u8* base,size_t requested,size_t written){
    if(!requested || !written)return requested;
    long pg=sysconf(_SC_PAGESIZE);
    if(pg<=0 || !base || uintptr_t(base)%pg)return requested;
    const size_t page=size_t(pg);
    const size_t pages=std::min(written,requested)/page;
    if(!pages)return requested;
    std::vector<unsigned char> flags(pages);
    if(mincore(base,pages*page,flags.data()))return requested;
    size_t held=0;
    for(auto v:flags)held+=size_t(v&1);
    return requested-held*page;
}
}
