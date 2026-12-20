#pragma once
#include "movement.hpp"
namespace flash {
// Cycle real expert bytes through reserved, disjoint slots on the same
// DMA queues as serving. The diagnostic placement stays unchanged so
// differences in timing cannot be attributed to changing GPU hit rates.
struct Traffic{
#ifdef FLASH_WIDTH_COMPARE
    static constexpr int bank=64,extra=16,first=layers*chosen*6;
#else
    static constexpr int bank=64,extra=16,first=layers*chosen*5;
#endif
    static constexpr int capacity=first+bank,total=capacity+bank;
    static constexpr size_t bytes=Resident::stride;
    Guard guard;
    int pace_us=0,count=0,cursor=0;
    int loc[total]{};
    Pool pool[2];
    std::unique_ptr<PlacementTransfers<Traffic>> lanes;
    explicit Traffic(Runner& run,Pool* src){
        for(int i=0;i<total;i++)loc[i]=i<capacity?i:~(i-capacity);
        guard.check(2*(bank+extra)*bytes);
        for(int r=0;r<2;r++){
            pool[r].allocate(r,(bank+extra)*bytes,true);
            for(int j=0;j<bank;j++){
                upload_expert(run.c[r]->hot.get(),first+j,src[r].base+j*bytes);
                std::memcpy(pool[r].base+j*bytes,src[r].base+(bank+j)*bytes,bytes);
            }
        }
        lanes=std::make_unique<PlacementTransfers<Traffic>>(run,*this,extra);
        require(lanes->register_pools(),"diagnostic pool registration");
        lanes->use_direct(true);
    }
    int select(const int* slots,Move* moves){
        for(int i=0;i<count;i++){
            int a=first+(cursor++%bank),b=a+bank;
            if(slots[a]>=0)std::swap(a,b);
            require(slots[a]<0 && slots[b]>=0,"traffic pairing");
            moves[i]={a,b};
        }
        return count;
    }
    void configure(int trial){
        commit();
        count=trial<=4?4*trial:12;
        pace_us=trial==5?600:0;
        lanes->use_direct(trial!=6);
    }
    void advance(){lanes->advance(*this);}
    void commit(){lanes->commit();}
    void reset(){commit();lanes->moved=0;lanes->waited=0;}
    void report(int tokens){
        require(lanes->moved==long(tokens)*count,"byte count");
        printf("traffic jobs=%d pace=%d swaps=%ld wait_ms=%.4f\n",
               count,pace_us,lanes->moved,lanes->waited*1000/tokens);
    }
    void check(Runner& run,Pool* src){
        commit();
        std::vector<u8> tmp(bytes);
        for(int r=0;r<2;r++){
            auto& c=*run.c[r];
            c.select();
            for(int i=0;i<bank*2;i++){
                int slot=loc[first+i];
                const u8* actual;
                if(slot<0)actual=pool[r].base+bytes*(~slot);
                else{
                    require(slot>=first && slot<capacity+extra,"bank slot");
                    HIP_OK(hipMemcpy(tmp.data(),resident_slot(c.hot.get(),slot),bytes,hipMemcpyDeviceToHost));
                    actual=tmp.data();
                }
                require(!std::memcmp(actual,src[r].base+bytes*i,bytes),"traffic byte mismatch");
            }
        }
        lanes->unregister_pools();
        printf("traffic PASS bytes=%zu\n",bytes*bank*4);
    }
};
}
