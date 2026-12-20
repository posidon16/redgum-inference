#pragma once
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <unistd.h>
#include <source_location>
#include <sys/syscall.h>
namespace flash {
// Monitor only a live decode step. Long prompt batches, thermal pauses,
// client backpressure and an idle open server have no token deadline.
struct StepWatch {
    struct alignas(64) State{
        std::atomic<const char*> value{"idle"};
        std::atomic<int> tid{0};
        void set(const char* v){value.store(v,std::memory_order_relaxed);}
        void identify(){
            static thread_local int id=int(syscall(SYS_gettid));
            tid.store(id,std::memory_order_relaxed);
        }
        void channel(char (&out)[64])const{
            int id=tid.load(std::memory_order_relaxed);
            if(!id)return;
            char path[80];
            snprintf(path,sizeof(path),"/proc/self/task/%d/wchan",id);
            if(auto* f=fopen(path,"r")){
                if(!fgets(out,64,f))out[0]=0;
                fclose(f);
            }
        }
    };
    State ranks[2],main,transfer[2];
    std::atomic<int> layer{-1},position{-1};
    std::atomic<unsigned> line{0},epoch{0};
    struct Token{
        StepWatch& w;
        Token(StepWatch& watch,int pos):w(watch){
            w.position=pos;w.layer=-1;w.line=0;
            w.main.identify();w.main.set("start");
            w.epoch.fetch_add(1,std::memory_order_release);
        }
        ~Token(){w.epoch.fetch_add(1,std::memory_order_release);}
    };
    std::jthread start(){
        return std::jthread([this](std::stop_token stop){
            unsigned prev=0,seen=0,same=0;
            int last=-1;
            while(!stop.stop_requested()){
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                unsigned current=epoch.load(std::memory_order_acquire);
                int at=layer.load();
                if(!(current&1) || current!=prev){seen=same=0;}
                else {
                    if(at!=last)same=0;
                    else if(++same==1 || same==5 || same==15 || same==30){
                        char a[64]{},b[64]{};
                        ranks[0].channel(a);ranks[1].channel(b);
                        auto stamp=std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
                        if(current==epoch.load(std::memory_order_acquire) && at==layer.load())
                            fprintf(stderr,"slow_layer epoch_ms=%lld samples=%u position=%d layer=%d main=%s line=%u ranks=%s,%s wchan=%s,%s transfers=%s,%s\n",
                              (long long)stamp,same,position.load(),at,main.value.load(),line.load(),
                              ranks[0].value.load(),ranks[1].value.load(),a,b,
                              transfer[0].value.load(),transfer[1].value.load());
                    }
                    seen++;
                }
                last=at;
                if(seen==50 || seen==200 || seen>=450){
                    fprintf(stderr,"step delay=%u position=%d layer=%d main=%s line=%u ranks=%s,%s transfers=%s,%s\n",
                      seen/10,position.load(),layer.load(),main.value.load(),line.load(),
                      ranks[0].value.load(),ranks[1].value.load(),transfer[0].value.load(),transfer[1].value.load());
                    if(seen>=450 && epoch.load(std::memory_order_acquire)==current)_exit(74);
                }
                prev=current;
            }
        });
    }
};
}
