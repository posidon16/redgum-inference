#pragma once
#include "trial.hpp"
#include "movement.hpp"
namespace flash {
// Freeze the same placement and order for each comparison. Include the
// final 129,280 scores as a stronger check than matching greedy IDs.
inline void check_links(Runner& run,Dynamic& source,int workers){
    source.active=false;
    source.transfers->commit();
    bool attention=std::getenv("DS_ATTENTION");
    if(!attention){
        for(int r=0;r<2;r++)run.c[r]->prepare_link(*run.c[1-r]);
        if(run.c[0]->peer_state && run.c[1]->peer_state)
            for(auto& c:run.c)c->capture_routes();
    }
    int previous=run.c[0]->mode;
    std::vector<int> expected;
    std::vector<float> logits(129280);
    double best=0;
    int selected=0;
    std::array<double,512> rates{};
    std::array<int,512> passes{};
    for(int round=0;round<2;round++){
        std::vector<int> tests={0,1,3,7,15,31,63,55,39,32,16};
        if(attention)tests={previous,previous|64,previous|128};
        if(round)std::reverse(tests.begin(),tests.end());
        for(int mode:tests){
            printf("link round=%d mode=%d\n",round,mode);
            for(auto& c:run.c)c->mode=mode;
            double elapsed;
            auto ids=trial(run,source,workers,&elapsed);
            if(expected.empty()){
                expected=ids;
                for(int i=0;i<2;i++)std::copy_n(run.c[i]->logits,64640,logits.data()+i*64640);
            }
            require(expected==ids,"peer path changed greedy output");
            for(int i=0;i<2;i++)require(!memcmp(run.c[i]->logits,logits.data()+i*64640,64640*sizeof(float)),
                "peer path changed logits");
            rates[mode]+=elapsed;
            passes[mode]++;
        }
    }
    for(int i=0;i<512;i++)if(passes[i]){
        double tps=64000.*passes[i]/rates[i];
        printf("link summary mode=%d pooled=%.3f\n",i,tps);
        if(tps>best){best=tps;selected=i;}
    }
    printf("link chosen mode=%d pooled=%.3f\n",selected,best);
    for(auto& c:run.c)c->mode=selected;
}
}

