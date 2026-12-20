#pragma once
#include "prompt.hpp"
namespace flash {
// Re-run a single position without advancing the cache. At an even
// (zero-based) position the pair compressor only writes its pending
// half. The ring and stride-one compressor replace the current key.
// All other keys are read-only, and the expert map is held constant.
inline void repeat_position(Runner& run,Dynamic& source,int token){
    const size_t pos=run.tokens.size();
    require(!(pos&1) && pos>=1024 && pos<flash256::capacity,"replay position");
    source.transfers->commit();
    bool active=source.active;
    source.active=false;
    int prev=run.c[0]->mode;
    int base=prev&63;
    std::vector<int> tests={base,base|64,base|128,base|256,base|320,base|384};
    std::vector<float> expected(129280);
    std::array<double,512> seconds{},attention{};
    std::array<int,512> changed{};
    int first=-1;
    for(int round=0;round<4;round++){
        if(round)std::reverse(tests.begin(),tests.end());
        for(int mode:tests){
            for(auto& c:run.c)c->mode=mode;
            std::fill_n(run.times,6,0.);
            const auto t=Resident::Clock::now();
            int id=run.step(token,source,true);
            seconds[mode]+=std::chrono::duration<double>(Resident::Clock::now()-t).count();
            attention[mode]+=run.times[0];
            run.tokens.pop_back();
            if(first<0){
                first=id;
                for(int r=0;r<2;r++)std::copy_n(run.c[r]->logits,64640,expected.data()+r*64640);
            }
            if(first!=id)changed[mode]++;
            for(int r=0;r<2;r++)
                if(memcmp(run.c[r]->logits,expected.data()+r*64640,64640*sizeof(float)))changed[mode]++;
        }
        source.guard.check();
    }
    for(int mode:tests){
        printf("repeat position=%zu mode=%d wall_ms=%.3f attention_ms=%.3f exact=%d\n",pos,mode,
               seconds[mode]*250.,attention[mode]*.25,int(!changed[mode]));
    }
    require(!changed[base],"unstable position replay");
    if(changed[prev])prev=base;
    for(auto& c:run.c)c->mode=prev;
    source.active=active;
}
}
