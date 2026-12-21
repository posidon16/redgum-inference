#pragma once
#include "engram.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace flash {
// One producer, one outstanding block. Queue all layer 1 heads before
// layer 14. No worker touches the caller's history or pinned GPU buffers.
class EngramReads {
    static constexpr int max_positions=6,heads=Engram::heads;
    const Engram& table;
    Engram::Rows ids[2][max_positions];
    Engram::Embedding rows[2][max_positions];
    std::mutex lock;
    std::condition_variable work,ready;
    int next=0,limit=0,remaining[2]{};
    bool stop=false;
    std::exception_ptr error;
    std::vector<std::thread> workers;
    void loop(){
        std::unique_lock guard(lock);
        for(;;){
            work.wait(guard,[&]{return stop || next<limit;});
            if(stop)return;
            int k=next++,layer=k>=limit/2;
            int pos=(k-layer*limit/2)/heads,head=k%heads;
            guard.unlock();
            std::exception_ptr failed;
            try{table.read_head(ids[layer][pos][head],rows[layer][pos].data()+head*Engram::width);}
            catch(...){failed=std::current_exception();}
            guard.lock();
            if(failed && !error)error=failed;
            if(!--remaining[layer])ready.notify_one();
        }
    }
    void close(){
        {std::lock_guard guard(lock);stop=true;}
        work.notify_all();
        for(auto& w:workers)w.join();
    }
public:
    EngramReads(const Engram& t,int n):table(t){
        require(n>=1 && n<=24,"Engram reader count");
        workers.reserve(n);
        try{for(int i=0;i<n;i++)workers.emplace_back(&EngramReads::loop,this);}
        catch(...){close();throw;}
    }
    ~EngramReads(){close();}
    void begin(std::span<const int> history,int n){
        require(n>=1 && n<=max_positions && history.size()>=size_t(n),"Engram block length");
        std::span<const int> rows[max_positions];
        for(int t=0;t<n;t++)rows[t]=history.first(history.size()-n+t+1);
        begin(std::span(rows,n));
    }
    void begin(std::span<const std::span<const int>> histories){
        int n=histories.size();
        require(n>=1 && n<=max_positions,"Engram history count");
        {
            std::lock_guard guard(lock);
            require(!remaining[0] && !remaining[1],"outstanding Engram reads");
            if(error)std::rethrow_exception(error);
            for(int l=0;l<2;l++)for(int t=0;t<n;t++)
                ids[l][t]=table.address(l?14:1,histories[t]);
            remaining[0]=remaining[1]=n*heads;
            next=0;limit=2*n*heads;
        }
        work.notify_all();
    }
    // The coordinator may borrow completed rows until its next begin().
    // No wait for outstanding reads or a reader holding the queue mutex.
    const Engram::Embedding* try_take(int i){
        require(i==0 || i==1,"Engram layer index");
        std::unique_lock guard(lock,std::try_to_lock);
        if(!guard || !limit || remaining[i])return nullptr;
        if(error)std::rethrow_exception(error);
        return rows[i];
    }
    const Engram::Embedding* take(int i){
        require(i==0 || i==1,"Engram layer index");
        std::unique_lock guard(lock);
        require(limit>0,"Engram batch not started");
        ready.wait(guard,[&]{return !remaining[i];});
        if(error)std::rethrow_exception(error);
        return rows[i];
    }
};
}
