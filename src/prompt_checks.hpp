#pragma once
#include <chrono>

namespace flash {
// The prefill thread owns this timer for one chunk. The lookahead
// reader must keep its own fresh temperature checks before SSD I/O.
struct PromptChecks {
    using Clock=std::chrono::steady_clock;
    Clock::time_point next{};
    template<class Guard> void layer(Guard& guard,int index,Clock::time_point now={}){
        guard.check();
        if(now==Clock::time_point{})now=Clock::now();
        // The first layer and both Engram layers always resample.
        // Resume per-layer checks within eight degrees of the pause.
        if(index==0 || index==1 || index==14 || now>=next){
            auto temperature=guard.throttle();
            next=temperature<65000 ? now+std::chrono::milliseconds(1000) : Clock::time_point{};
        }
    }
};
}
