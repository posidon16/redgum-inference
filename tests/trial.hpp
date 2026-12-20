#pragma once
#include "resident.hpp"
#include <ctime>
using namespace flash;
using Clock=std::chrono::steady_clock;
double difference(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
template<class Source>std::vector<int> trial(Runner& run,Source& source,int n,double* wall=nullptr){
    run.tokens.clear();
    std::fill_n(run.hist,7,0);
    std::fill_n(run.times,6,0.);
    auto start=Clock::now();
    int token=-1;
    for(int id:{671,6102,294,8760,344})token=run.step(id,source,id==344);
    double pt=difference(start);
    printf("workers=%d first=%d score=%.8g prompt_s=%.6f\n",n,token,run.c[token/64640]->logits[token%64640],pt);
    require(token==11111,"reference token");
    std::vector<int> ids;
    std::fill_n(run.hist,7,0);
    std::fill_n(run.times,6,0.);
    auto cpu0=std::clock();
    start=Clock::now();
    for(int i=0;i<64;i++){
        ids.push_back(token);
        token=run.step(token,source,true);
        if(i%16==15)source.guard.check();
    }
    double seconds=difference(start),cpu=(std::clock()-cpu0)/double(CLOCKS_PER_SEC);
    if(wall)*wall=1000.*seconds;
    int hits=0;
    for(int i=0;i<=6;i++)hits+=i*run.hist[i];
    printf("workers=%d greedy=%.3f cpu_core_s_per_token=%.4f avg_cpu=%.2f gpu_pct=%.2f bins",
        n,64/seconds,cpu/64,cpu/seconds,100.*hits/(64*layers*chosen));
    for(auto count:run.hist)printf(" %d",count);
    printf("\nms/token attention route ffn finish head other");
    for(double v:run.times)printf(" %.3f",v/64.);
    printf("\nids");
    for(int v:ids)printf(" %d",v);
    printf("\n");
    return ids;
}
