#pragma once
#include <atomic>
#include <thread>
#include <exception>
#include <immintrin.h>
#include <cerrno>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdio>

namespace flash {
// The sequence is both the predicate and the futex word. An early wake
// makes FUTEX_WAIT_PRIVATE return EAGAIN. Short timed waits also cause
// the receiver to recheck the predicate without relying on another job.
class Partner {
    struct alignas(64) Signal {
        std::atomic<unsigned> value{0};
        static_assert(sizeof(value)==4 && std::atomic<unsigned>::is_always_lock_free);
        void post(unsigned next){
            value.store(next,std::memory_order_release);
            if(syscall(SYS_futex,&value,FUTEX_WAKE_PRIVATE,1,nullptr,nullptr,0)<0)
                std::terminate();
        }
        unsigned wait(unsigned seen,bool bounded){
            for(int i=0;i<2048;i++){
                unsigned n=value.load(std::memory_order_acquire);
                if(n!=seen)return n;
                _mm_pause();
            }
            const timespec interval{0,100000000};
            int timeouts=0;
            for(;;){
                unsigned n=value.load(std::memory_order_acquire);
                if(n!=seen)return n;
                if(syscall(SYS_futex,&value,FUTEX_WAIT_PRIVATE,seen,&interval,nullptr,0)<0){
                    if(errno==EINTR || errno==EAGAIN)continue;
                    if(errno!=ETIMEDOUT)std::terminate();
                    if(bounded && ++timeouts>=900 && value.load(std::memory_order_acquire)==seen){
                        fprintf(stderr,"FAIL secondary rank timeout at job %u\n",seen+1);
                        _exit(73);
                    }
                }
            }
        }
    };
    Signal job,done;
    unsigned serial=0;
    void(*fn)(void*)=nullptr;
    void* arg=nullptr;
    std::exception_ptr error;
    std::thread thread;
    void loop(){
        unsigned last=0;
        for(;;){
            last=job.wait(last,false);
            if(!fn)return;
            try{fn(arg);}catch(...){error=std::current_exception();}
            done.post(last);
        }
    }
public:
    Partner():thread([this]{loop();}){}
    ~Partner(){fn=nullptr;job.post(++serial);thread.join();}
    template<class F>void both(F fun){
        auto last=serial;
        error=nullptr;
        fn=[](void* p){(*static_cast<F*>(p))(1);};
        arg=&fun;
        job.post(++serial);
        std::exception_ptr local;
        try{fun(0);}catch(...){local=std::current_exception();}
        done.wait(last,true);
        if(error)std::rethrow_exception(error);
        if(local)std::rethrow_exception(local);
    }
};
}
