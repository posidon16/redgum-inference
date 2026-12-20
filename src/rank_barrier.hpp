#pragma once
#include <atomic>
#include <immintrin.h>
#include <stdexcept>
namespace flash {
// Called only while a token is active. One writer per cache line.
// Both queues are synchronized before advertising a result to the other rank.
struct RankBarrier {
    struct alignas(64) Clock {std::atomic<int> tick{0};};
    Clock progress[2];
    alignas(64) std::atomic<bool> failed{false};
    void arrive(int rank,int step){
        progress[rank].tick.store(step,std::memory_order_release);
        while(progress[1-rank].tick.load(std::memory_order_acquire)<step){
            if(failed.load(std::memory_order_acquire))throw std::runtime_error("other rank interrupted");
            _mm_pause();
        }
    }
};
}

