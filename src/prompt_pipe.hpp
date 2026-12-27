#pragma once
#include "resident.hpp"
#include "assist_store.hpp"
#include <fstream>
namespace flash {
// Only for registered expert pools. Each layer keeps its placement
// through its final read and no GPU expert slots are borrowed when using the draft workspace.
// Each rank owns a copy stream. Recycle a device slot only after the final
// kernel reading it has finished, and keep all reductions in route order.
class PromptPipe {
    static constexpr int depth=8;
    static constexpr size_t bytes=Resident::stride;
    Arena transfer;
    u8* ring;
    hipEvent_t ready[depth]{},consumed[depth]{};
    int look=0,order[layers*experts],skip[experts];
    static constexpr int ahead=96;
    u8* staging[ahead]{};
public:
    // Fill unused high history rows first. Only the remaining slots
    // borrow from the draft and count towards its restoration budget.
    template<class Workspace> void reserve(Workspace& w,int n,const AssistStore* loan){
        look=0;
        if(n<4096 || !w.draft || !w.cache_draft || !w.extra)return;
        if(loan){
            auto rows=loan->staging(w.c.card);
            require(rows.size()<=ahead,"history staging capacity");
            for(auto* row:rows)staging[look++]=row;
        }
        int cap=std::min(w.limit,int(w.room_limit/bytes));
        int extra=std::clamp(cap-int(w.extra/bytes),0,loan?ahead-look:48);
        if(!extra)return;
        for(int i=0;i<extra;i++)staging[look++]=w.draft+w.extra+i*bytes;
        w.extra+=extra*bytes;
        w.room=std::max(w.room,((w.extra+w.chunk-1)/w.chunk)*w.chunk);
        require(w.extra<=w.limit*bytes && w.room<=w.limit*bytes,"draft loan capacity");
    }
    void lend(int r,AssistStore& store){store.add(r,ring,depth*bytes);}
    void preload(int l,Resident& source){
        if(!look)return;
        transfer.select();
        int ix[experts],n=0;
        auto* loc=&source.loc[l*experts];
        std::fill_n(skip,experts,-1);
        for(int e=0;e<experts;e++)if(loc[e]<0)ix[n++]=e;
        int take=std::min(n,look);
        auto scores=order+l*experts;
        std::partial_sort(ix,ix+take,ix+n,[&](int a,int b){return scores[a]<scores[b];});
        for(int i=0;i<take;i++){
            skip[ix[i]]=i;
            transfer.put(staging[i],source.pool[transfer.card].base+(~loc[ix[i]])*bytes,bytes);
        }
    }
    explicit PromptPipe(int r):transfer(r),ring(transfer.allocate<u8>(depth*bytes)){
        std::ifstream file("build/fixtures/order");
        std::fill_n(order,layers*experts,-1);
        for(int j=0;j<layers*experts;j++){
            int id;
            require(bool(file>>id) && id>=0 && id<layers*experts && order[id]<0,"placement order");
            order[id]=j;
        }
        for(int k=0;k<depth;k++){
            HIP_OK(hipEventCreateWithFlags(ready+k,hipEventDisableTiming));
            HIP_OK(hipEventCreateWithFlags(consumed+k,hipEventDisableTiming));
        }
    }
    ~PromptPipe(){
        (void)hipSetDevice(transfer.card);
        (void)hipStreamSynchronize(transfer.stream);
        for(int k=0;k<depth;k++){
            if(ready[k])(void)hipEventDestroy(ready[k]);
            if(consumed[k])(void)hipEventDestroy(consumed[k]);
        }
    }
    template<class Batch,class Groups>
    void evaluate(Batch& d,int l,const Groups& groups,Resident& source){
        auto& c=d.c;auto& p=d.p;
        struct Job{int id,count,loc;};
        Job jobs[experts];
        const u8* host[experts];
        int n=0,total=0;
        for(int e=0;e<experts;e++){
            int count=groups.starts[e+1]-groups.starts[e];
            if(!count)continue;
            int loc=source.loc[l*experts+e];
            if(look && skip[e]>=0)loc=layers*experts+skip[e];
            jobs[n++]={e,count,loc};
        }
        for(int j=0;j<n;j++)if(jobs[j].loc<0)
            host[total++]=source.pool[c.card].base+bytes*(~jobs[j].loc);
        if(look){
            HIP_OK(hipEventRecord(ready[0],transfer.stream));
            HIP_OK(hipStreamWaitEvent(c.stream,ready[0],0));
        }
        auto enqueue=[&](int t){
            int k=t%depth;
            if(t>=depth)HIP_OK(hipStreamWaitEvent(transfer.stream,consumed[k],0));
            transfer.put(ring+bytes*k,host[t],bytes);
            HIP_OK(hipEventRecord(ready[k],transfer.stream));
        };
        for(int t=0;t<std::min(depth,total);t++)enqueue(t);
        c.put(p.items,d.items,p.n*chosen);
        auto table=device_lut(c.hot.get());
        ds::prompt_shared(p,c.layer[l],table,c.stream);
        int t=0;
        for(int i=0;i<n;i++){
            auto [e,count,loc]=jobs[i];
            int k=t%depth;
            const u8* dev;
            if(loc<0){
                HIP_OK(hipStreamWaitEvent(c.stream,ready[k],0));
                dev=ring+k*bytes;
            }else if(loc>=layers*experts)dev=staging[loc-layers*experts];
            else dev=resident_slot(c.hot.get(),loc);
            ds::prompt_expert(p,dev,groups.starts[e],count,table,c.stream);
            if(loc<0){
                if(t+depth<total){
                    HIP_OK(hipEventRecord(consumed[k],c.stream));
                    enqueue(t+depth);
                }
                ++t;
            }
        }
        ds::prompt_sum(p,c.stream);
        c.get(d.partial,p.partial,p.n*hidden);
    }
};
}

