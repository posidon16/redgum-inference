#pragma once
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include "expert.hpp"
using namespace flash;
constexpr size_t slots=48,step=mx::Active::unit,bytes=slots*step;
struct Pool{
    u8* data;
    Pool(int rank,int placement){
        data=(u8*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
        require(data!=MAP_FAILED,"pool");
        // 0 local node pair, 1 all four nodes, 2 cross pair, 3
        // complementary cross pair. Worker affinity stays unchanged.
        unsigned long masks[4][2]={{3,12},{15,15},{5,10},{9,6}};
        unsigned long mask=masks[placement][rank];
        require(!syscall(SYS_mbind,data,bytes,MPOL_INTERLEAVE,&mask,5UL,0u),"mbind");
        require(!madvise(data,bytes,MADV_NOHUGEPAGE),"4 KiB pages");

    }
    ~Pool(){munmap(data,bytes);}
    u8* at(size_t i){return data+i%slots*step;}
};
