#pragma once
#include "engram.hpp"
#include <condition_variable>
#include <thread>
#include <mutex>
#include <atomic>
namespace flash {
// One prompt producer. A worker processes all 24 heads of a position.
// A worker that hits a cached row can take the next outstanding position
// without waiting for workers blocked on SSD reads. All spans are borrowed
// only during fetch(). A failure joins the other readers before returning.
class PromptReads{
    const Engram& table;
    std::mutex lock;
    std::condition_variable work,done;
    std::atomic<int> cursor{0};
    long generation=0;
    bool stop=false;
    int remaining=0,layer=0,start=0,count=0;
    std::span<const int> tokens;
    Engram::Embedding* rows=nullptr;
    std::exception_ptr error;
    std::vector<std::thread> workers;
    void loop(){
        long seen=0;
        std::unique_lock guard(lock);
        for(;;){
            work.wait(guard,[&]{return stop || generation!=seen;});
            if(stop)return;
            seen=generation;
            guard.unlock();
            std::exception_ptr failed;
            try{
                for(;;){
                    int t=cursor.fetch_add(1,std::memory_order_relaxed);
                    if(t>=count)break;
                    if(tokens[start+t]==129264){rows[t].fill(0);continue;}
                    auto id=table.address(layer,tokens.first(start+t+1));
                    table.read(id,rows[t]);
                }
            }catch(...){failed=std::current_exception();}
            guard.lock();
            if(failed && !error)error=failed;
            if(!--remaining)done.notify_one();
        }
    }
    void close(){
        {std::lock_guard guard(lock);stop=true;}
        work.notify_all();
        for(auto& w:workers)if(w.joinable())w.join();
    }
public:
    PromptReads(const Engram& t,int n):table(t){
        require(n>=1 && n<=32,"prompt reader count");
        workers.reserve(n);
        try{for(int i=0;i<n;i++)workers.emplace_back(&PromptReads::loop,this);}
        catch(...){close();throw;}
    }
    ~PromptReads(){close();}
    void fetch(int l,std::span<const int> ids,int base,int n,Engram::Embedding* dst){
        require((l==1 || l==14) && n>=1 && n<=1024 && base>=0 &&
                size_t(base)+n<=ids.size() && dst,"prompt read range");
        std::unique_lock guard(lock);
        require(!remaining,"outstanding prompt read");
        tokens=ids;rows=dst;start=base;count=n;layer=l;
        error=nullptr;cursor.store(0,std::memory_order_relaxed);
        remaining=int(workers.size());generation++;
        work.notify_all();
        done.wait(guard,[&]{return !remaining;});
        tokens={};rows=nullptr;
        if(error)std::rethrow_exception(error);
    }
};
}
