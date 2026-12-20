#pragma once
#include "model.hpp"
#include <algorithm>
#include <sys/mman.h>

namespace flash {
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
