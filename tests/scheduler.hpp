#pragma once
#include "movement.hpp"
#include <ctime>
namespace flash {
inline void schedule_probe(Runner& run,Dynamic& source,int workers){
    require(workers<=40 && !(run.c[0]->mode&32),"scheduling setup");
    std::ifstream file("build/fixtures/scheduler");
    std::vector<int> prompt;
    for(int id;file>>id;)prompt.push_back(id);
    require(!prompt.empty() && prompt.size()<=128,"scheduler fixture");
    std::vector<int> expected;
    std::vector<float> logits(129280);
    cpu_set_t original[2];
    run.both([&](int r){require(!pthread_getaffinity_np(pthread_self(),sizeof(cpu_set_t),&original[r]),"get producer affinity");},false);
    int route=run.c[0]->route_opt,mode=run.c[0]->mode;
    require(!(mode&8),"scheduler needs uncaptured routing");
    bool completion=std::getenv("DS_COMPLETION");
    bool exchanges=std::getenv("DS_AFTER_SUITE");
    if(exchanges)for(auto& c:run.c)c->setup_exchange();
    if(completion)for(auto& c:run.c)c->init_completion();
    auto configure=[&](int opt){
        run.dispatch=(opt>>9)&7;
        run.exchange=(opt>>12)&3;
        run.both([&](int r){
            run.c[r]->Arena::sync();
            run.c[r]->sync_opt=(opt>>6)&7;
            run.c[r]->route_opt=route|((opt&24)>>1);
            run.c[r]->mode=mode|((opt&32)>>1);
            cpu_set_t mask=original[r];
            if(opt&1){
                CPU_ZERO(&mask);CPU_SET(r*24+22,&mask);CPU_SET(r*24+23,&mask);
            }
            require(!pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask),"producer affinity");
            run.cpu[r]->set_spins(opt&4?256:opt&2?65536:8192);
        },false);
    };
    auto evaluate=[&](int opt,int round){
        source.transfers->commit();
        run.tokens.clear();
        int id=-1;
        for(size_t i=0;i<prompt.size();i++)id=run.step(prompt[i],source,i+1==prompt.size());
        std::vector<int> answer;
        std::fill_n(run.times,6,0.);
        std::fill_n(run.hist,7,0);
        StageTiming profile;
        run.timing=&profile;
        auto start=Resident::Clock::now();
        auto cpu0=std::clock();
        for(int i=0;i<96;i++){
            if(i%16==0)source.guard.check();
            answer.push_back(id);id=run.step(id,source,true);
        }
        double elapsed=std::chrono::duration<double>(Resident::Clock::now()-start).count();
        double cpu=(std::clock()-cpu0)/double(CLOCKS_PER_SEC);
        run.timing=nullptr;
        if(expected.empty()){
            expected=answer;
            for(int r=0;r<2;r++)std::copy_n(run.c[r]->logits,64640,logits.data()+64640*r);
        }
        require(answer==expected,"schedule changed answer");
        for(int r=0;r<2;r++)require(!memcmp(logits.data()+64640*r,run.c[r]->logits,64640*sizeof(float)),"schedule changed scores");
        int hits=0;
        for(int i=0;i<=6;i++)hits+=run.hist[i]*i;
        printf("scheduling round=%d mode=%d wall=%.6f cpu_s=%.6f tokens_s=%.3f cores=%.3f hits=%d attn_ms=%.3f route_ms=%.3f ffn_ms=%.3f\n",
               round,opt,elapsed,cpu,96./elapsed,cpu/elapsed,hits,run.times[0]/96.,run.times[1]/96.,run.times[2]/96.);
        profile.dump();
    };
    auto prior=source.active;
    source.active=true;
    evaluate(0,-1);
    source.transfers->commit();
    source.active=false;
    std::vector<int> order{0,1,3,2,4,5,8,16,24,32,56};
    if(completion){
        order={0,24,28,60,92,156,220,540,1052,2076,3100,3612,3644,3836,3640};

    }
    if(exchanges){
        order={3644,3640,3642,3644+4096,3644+8192,3644+12288};
    }
    for(int round=0;round<2;round++){
        if(round)std::reverse(order.begin(),order.end());
        for(int opt:order){printf("begin schedule round=%d mode=%d\n",round,opt);configure(opt);evaluate(opt,round);}
    }
    configure(0);source.active=prior;
    printf("scheduling PASS\n");
}
}
