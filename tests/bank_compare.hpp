#pragma once
#include "short_model.hpp"
// Match the full engine's registration on both copies. Only the CPU
// weights change physical address. The tested transfer stream retains
// its own disjoint buffers and identical byte counts in every trial.
struct TestBanks {
    Pool crossed[2];
    struct Piece {int rank;u8* p;};
    std::vector<Piece> pinned;
    WorkingSet& source;
    bool swapped=false;
    explicit TestBanks(WorkingSet& s):source(s){
        size_t n=s.host[0].length;
        s.guard.check(4*n);
        for(int r=0;r<2;r++){
            crossed[r].allocate(r,n,true);
            unsigned long mask=r?10:5;
            require(!syscall(SYS_mbind,crossed[r].base,n,MPOL_INTERLEAVE,&mask,5ul,0ul),"bank binding");
        }
    }
    void pin(){
        constexpr size_t stride=Resident::stride*512;
        for(int r=0;r<2;r++){
            HIP_OK(hipSetDevice(r));
            for(auto p:{source.host+r,crossed+r}){
                for(size_t i=0;i<p->length;i+=stride){
                    source.guard.check();
                    HIP_OK(hipHostRegister(p->base+i,std::min(p->length-i,stride),hipHostRegisterDefault));
                    pinned.push_back({r,p->base+i});
                }
            }
        }
        printf("registered both pools pieces=%zu\n",pinned.size());
    }
    void select(bool cross){
        if(swapped==cross)return;
        for(int r=0;r<2;r++)std::swap(source.host[r].base,crossed[r].base);
        swapped=cross;
    }
    void refresh(){
        require(!swapped,"copy direction");
        if(pinned.empty())pin();
        for(int r=0;r<2;r++){
            size_t n=source.used*Resident::stride;
            std::memcpy(crossed[r].base,source.host[r].base,n);
            require(!memcmp(crossed[r].base,source.host[r].base,n),"bank mismatch");
        }
    }
    void close(){
        select(false);
        while(!pinned.empty()){
            auto [r,p]=pinned.back();
            HIP_OK(hipSetDevice(r));
            HIP_OK(hipHostUnregister(p));
            pinned.pop_back();
        }
    }
    ~TestBanks(){
        select(false);
        for(auto [r,p]:pinned){
            (void)hipSetDevice(r);(void)hipHostUnregister(p);
        }
    }
};
