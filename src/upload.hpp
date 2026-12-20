#pragma once
#include "copy_team.hpp"
namespace flash {
// A host slot can be refilled once its copy ends. A device slot can
// be overwritten only after the last kernel that reads it finishes.
class Upload {
    static constexpr int depth=3;
    static constexpr size_t bytes=Resident::stride;
    Arena transfer;
    struct Slot{
        hipEvent_t ready{},consumed{};
        u8 *host{},*device{};
        bool used=false;
        ~Slot(){
            if(ready)(void)hipEventDestroy(ready);
            if(consumed)(void)hipEventDestroy(consumed);
        }
    } ring[depth];
    int at=0;
    CopyTeam team;
public:
    explicit Upload(int rank,int count=1):transfer(rank),team(rank,count){
        for(auto& slot:ring){
            slot.host=transfer.pinned<u8>(bytes);
            slot.device=transfer.allocate<u8>(bytes);
            require(!(uintptr_t(slot.host)%32),"aligned staging");
            HIP_OK(hipEventCreateWithFlags(&slot.ready,hipEventDisableTiming));
            HIP_OK(hipEventCreateWithFlags(&slot.consumed,hipEventDisableTiming));
        }
    }
    ~Upload(){
        (void)hipSetDevice(transfer.card);
        (void)hipStreamSynchronize(transfer.stream);
    }
    const u8* enqueue(const u8* data,ds::Stream compute){
        auto& s=ring[at];
        if(s.used){
            HIP_OK(hipEventSynchronize(s.ready));
            HIP_OK(hipStreamWaitEvent(transfer.stream,s.consumed,0));
        }
        team.run(s.host,data);
        transfer.put(s.device,s.host,bytes);
        HIP_OK(hipEventRecord(s.ready,transfer.stream));
        HIP_OK(hipStreamWaitEvent(compute,s.ready,0));
        return s.device;
    }
    void used(ds::Stream compute,const u8* data){
        auto& s=ring[at];
        if(data!=s.device)return;
        HIP_OK(hipEventRecord(s.consumed,compute));
        s.used=true;at=(at+1)%depth;
    }
};
}

