#pragma once
#include "movement.hpp"
#include <ctime>
namespace flash {
inline void adaptive_probe(Runner& run,Dynamic& source,int workers){
    require(run.dispatch==7 && workers==32 && source.active,"adaptive setup");
    std::ifstream file("build/fixtures/scheduler");
    std::vector<int> prompt;
    for(int id;file>>id;)prompt.push_back(id);
    require(!prompt.empty() && prompt.size()<=128,"adaptive fixture");
    auto prime=[&]{
        run.tokens.clear();
        int id=-1;
        for(size_t i=0;i<prompt.size();i++)id=run.step(prompt[i],source,i+1==prompt.size());
        return id;
    };
    source.transfers->commit();
    int first=prime();
    source.transfers->commit();
    const auto placement=source.loc;
    const auto history=source.heat;
    struct Test{
        const char* name;
        int budget=12;
        float margin=1.f,ratio=1.f;
        bool split=false;
        int threads=32,pauses=256,flags=0;
    };
    std::vector<Test> cases{
        {"base"},{"fixed",0},{"two",2},{"four",4},{"eight",8},
        {"moderate",12,1.25f,1.25f},{"strict",12,2.25f,1.75f},
        {"parallel",12,1,1,true},{"parallel24",12,1,1,true,24},
        {"parallel40",12,1,1,true,40},{"parallel44",12,1,1,true,44},
        {"parallelspin",12,1,1,true,32,8192},
        {"busy32",12,1,1,true,32,65536},{"busy24",12,1,1,true,24,65536},
        {"combined",12,1.25f,1.25f,true},
        {"combined40",12,1.25f,1.25f,true,40},
        {"combined4",4,1,1,true}
    };
    bool direct=false;
    if(std::getenv("DS_AHEAD")){
        direct=source.transfers->register_pools();
        if(direct)source.transfers->check_direct();
        run.c[0]->init_completion();
        for(auto& c:run.c)c->setup_exchange();
        cases.clear();
        auto add=[&](const char* name,int flags,int workers=32,int spins=256){
            cases.push_back({name,12,1,1,true,workers,spins,flags});
        };
        add("staged",8);
        add("control",0);
        add("wake",1);
        add("share",2);
        add("pair",3);
        add("event",4);
        add("eventwake",5);
        add("eventshare",6);
        add("all",7);
        add("wake24",1,24);
        add("wake40",1,40);
        add("pair24",3,24);
        add("pair40",3,40);
        cases.push_back({"strictstage",12,2.25f,1.75f,false,32,256,8});
        cases.push_back({"strictdirect",12,2.25f,1.75f,false,32,256,0});
        add("spin",0,32,65536);

        add("spinevent",6,32,65536);
    }
    int current=workers;
    auto configure=[&](Test test){
        source.transfers->use_direct(direct && !(test.flags&8));
        run.parallel_submit=test.split;
        run.wake_ahead=test.flags&1;
        run.share_ahead=test.flags&2;
        run.exchange=(test.flags&4)?1:0;
        for(int r=0;r<2;r++){
            if(current!=test.threads){
                run.cpu[r].reset();
                run.cpu[r]=std::make_unique<Team>(r,test.threads/2,run.c[r]->lut.data());
            }
            run.cpu[r]->set_spins(test.pauses);
        }
        current=test.threads;
        Policy config;
        config.limit=test.budget;
        config.min_gain=test.margin;
        config.relative=test.ratio;
        source.heat.configure(config);
    };
    constexpr int steps=128;
    std::vector<int> reference;
    std::vector<float> scores(129280);
    // First use of the adaptive loop can include one-time allocations.
    // Warm it separately. The first timed trial still establishes the reference.
    configure(cases.front());
    for(int id=first,i=0;i<steps;i++)id=run.step(id,source,true);
    source.transfers->commit();
    for(int round=0;round<2;round++){
        if(round)std::reverse(cases.begin(),cases.end());
        for(auto test:cases){
            source.guard.check();
            printf("begin adaptive round=%d name=%s\n",round,test.name);
            source.transfers->restore_set(placement);
            source.active=false;
            source.heat=history;
            configure(test);
            int id=prime();
            require(first==id,"adaptive warmup");
            source.active=true;
            std::vector<int> answer;
            answer.reserve(steps);
            std::fill_n(run.times,6,0.);
            std::fill_n(run.hist,7,0);
            auto swaps=source.transfers->moved;
            auto wait=source.transfers->waited;
            StageTiming metrics;
            run.timing=&metrics;
            auto cpu0=std::clock();
            auto start=Resident::Clock::now();
            for(int i=0;i<steps;i++){
                id=run.step(id,source,true);
                answer.push_back(id);
                if(i%32==31)source.guard.check();
            }
            source.transfers->commit();
            double elapsed=std::chrono::duration<double>(Resident::Clock::now()-start).count();
            double cpu=(std::clock()-cpu0)/double(CLOCKS_PER_SEC);
            run.timing=nullptr;
            if(reference.empty()){
                reference=answer;
                for(int r=0;r<2;r++)std::copy_n(run.c[r]->logits,64640,scores.data()+64640*r);
            }
            require(answer==reference,"adaptive output changed");
            for(int r=0;r<2;r++)require(!memcmp(scores.data()+64640*r,run.c[r]->logits,64640*sizeof(float)),"adaptive logits changed");
            int hits=0;
            for(int i=0;i<=chosen;i++)hits+=run.hist[i]*i;
            printf("adaptive round=%d name=%s tokens=%d seconds=%.6f cpu=%.6f tps=%.3f cores=%.2f hits=%d swaps=%ld wait=%.6f attention=%.3f route=%.3f experts=%.3f\n",
                 round,test.name,steps,elapsed,cpu,steps/elapsed,cpu/elapsed,hits,source.transfers->moved-swaps,
                 source.transfers->waited-wait,run.times[0]/steps,run.times[1]/steps,run.times[2]/steps);
            metrics.dump();
        }
    }
    configure({"base"});
    source.transfers->use_direct(false);
    printf("adaptive PASS\n");
}
}
