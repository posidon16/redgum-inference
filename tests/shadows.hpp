#pragma once
#include "mx_layout.h"
// Estimate the reuse of the original host half after GPU promotion.
// A retained copy is evicted before we see any future routes. Discard
// everything on entering grouped prefill to model sharing its workspace.
struct Shadows {
    struct Stock {
        int budget;
        bool by_heat,clear;
        std::vector<int> ids;
        long offered=0,saved=0,clears=0;
        void step(const flash::Move* moves,int count,const flash::Heat& heat,bool timed){
            if(!count)return;
            for(int i=0;i<count;i++){
                int e=moves[i].out;
                auto at=std::find(ids.begin(),ids.end(),e);
                if(timed)offered++;
                if(at==ids.end())continue;
                if(timed)saved++;
                ids.erase(at);
            }
            for(int i=0;i<count;i++)ids.push_back(moves[i].in);
            if(int(ids.size())<=budget)return;
            if(by_heat){
                std::nth_element(ids.begin(),ids.begin()+budget,ids.end(),[&](int a,int b){
                    return heat.score(a)<heat.score(b) || (heat.score(a)==heat.score(b) && a<b);
                });
                ids.resize(budget);
            }else ids.erase(ids.begin(),ids.end()-budget);
        }
    };
    std::vector<Stock> stores;
    Shadows(){
        for(int n:{64,128,256,320,384,512,768,1024,2048,3112})
            for(bool clear:{true,false})for(bool heat:{true,false})stores.push_back({n,heat,clear,{}});
    }
    void prefill(){
        for(auto& a:stores)if(a.clear){a.ids.clear();a.clears++;}
    }
    void step(const flash::Move* moves,int n,const flash::Heat& heat,bool timed){
        for(auto& a:stores)a.step(moves,n,heat,timed);
    }
    void report(long steps,long swaps){
        printf("slots GiB     policy clear offers hits eliminated_pct saved_MB_token\n");
        for(auto& a:stores){
            require(a.offered==swaps && a.saved<=swaps,"shadow totals");
            double footprint=2.*mx::Layout<true>::unit;
            printf("%4d %6.2f %7s %5ld %6ld %5ld %9.2f %9.2f\n",a.budget,
              footprint*a.budget/(1ull<<30),a.by_heat?"coldest":"newest",a.clears,swaps,a.saved,
              100.*a.saved/swaps,footprint*a.saved/steps/1e6);
        }
    }
};
