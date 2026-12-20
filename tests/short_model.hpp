#pragma once
// Profile real single-token forward passes without the full model load.
// The warm-up reads each newly selected expert from the checkpoint. The
// following passes reset KV state by starting again at position zero.
// Both CPU and GPU weights are resident for this short, fixed diagnostic.
#include "resident.hpp"
#include "heat.hpp"
#include "traffic.hpp"
#include <ctime>
using namespace flash;
using Clock=std::chrono::steady_clock;
constexpr int phrase[]={671,6102,294,8760,344};
constexpr int steps=sizeof(phrase)/sizeof(phrase[0]);
constexpr int capacity=layers*chosen*steps;
struct WorkingSet{
    static constexpr size_t stride=Resident::stride;
    Direct reader;
    Guard guard;
    Pool host[2];
    int index[layers*experts]{};
    int used=0,origin=0;
    const int budget;
    bool loaded=false;
    int mix=0;
    Traffic* traffic=nullptr;
    void after(){if(traffic)traffic->advance();}
    long hits=0;
    ds::Selection routes[6][layers]{};
    explicit WorkingSet(const Model& m,int n=capacity):reader(m,chosen),budget(n){
        guard.check(2*budget*stride);
        for(int r=0;r<2;r++)host[r].allocate(r,budget*stride,true);
    }
    Plan prepare(Runner& run,int l,const ds::Selection& route){
        return at(int(run.tokens.size())-1,run,l,route);
    }
    Plan at(int pos,Runner& run,int l,const ds::Selection& route){
        pos-=origin;
        require(pos>=0 && pos<6,"diagnostic position");
        auto& previous=routes[pos][l];
        if(!loaded){
            previous=route;
            if(!(l%4)){guard.check();guard.throttle();}
            int add[chosen]{};
            for(int k=0;k<chosen;k++){
                auto& entry=index[l*experts+route.id[k]];
                if(!entry)add[k]=entry=++used;
            }
            require(used<=budget,"working set too large");
            reference::parallel(chosen,[&](int i){
                if(!add[i])return;
                auto data=reader.read(i,l,route.id[i]);
                for(int r=0;r<2;r++)pack_rank(data,r,host[r].base+(add[i]-1)*stride);
            });
            for(int i=0;i<chosen;i++)if(add[i])for(int r=0;r<2;r++)
                upload_expert(run.c[r]->hot.get(),add[i]-1,host[r].base+(add[i]-1)*stride);
        }else{
            require(!memcmp(&previous,&route,sizeof(route)),"route changed");
        }
        Plan p;
        for(int k=0;k<chosen;k++){
            int id=l*experts+route.id[k],slot=index[id]-1;
            require(slot>=0 && slot<used,"unknown slot");
            // Stable independent placement for a mixed scheduling test.
            auto hash=(uint32_t(id)*2654435761u)^(uint32_t(id)*367349u>>4);
            if(mix && hash%(mix==2?4:5)==0)p.host(k,host[0].base+slot*stride,host[1].base+slot*stride);
            else p.gpu(k,slot);
        }
        hits+=p.local;return p;
    }
};
