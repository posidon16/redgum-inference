#pragma once
#include "prompt.hpp"
#include <random>
namespace flash {
// Compare every score, ID and routing weight. All-zero activations
// with a zero correction vector also exercise the tie break explicitly.
inline void route_check(Chunk& d){
    auto& c=d.c;
    c.select();
    auto& p=d.p;
    auto zeros=c.allocate<float>(experts);
    HIP_OK(hipMemset(zeros,0,sizeof(float)*experts));
    std::mt19937 random(2305);
    for(int n:{1,67,2048}){
        std::vector<u16> x(size_t(n)*hidden);
        for(int i=hidden;i<n*hidden;i++)x[i]=bf((int(random()%1025)-512)/256.f);
        c.put(p.x,x.data(),x.size());
        std::vector<float> ref(size_t(n)*experts),score(ref.size());
        std::vector<ds::Selection> expected(n),actual(n);
        auto issue=[&](int opt,int l,bool tied){
            const auto& w=c.layer[l];
            ds::route_kernel(p.x,p.score,p.route,n,w.router,tied?zeros:w.correction,nullptr,opt,c.stream,w.router_bf,w.router_mode);
        };
        for(bool tied:{true,false})for(int l:{0,13,39})for(int opt=0;opt<4;opt++){
            issue(opt,l,tied);
            c.get(score.data(),p.score,score.size());c.get(actual.data(),p.route,n);c.sync();
            if(!opt){ref=score;expected=actual;}
            require(!memcmp(ref.data(),score.data(),ref.size()*4),"router score drift");
            require(!memcmp(expected.data(),actual.data(),n*sizeof(ds::Selection)),"expert selection drift");
            if(tied)for(int i=0;i<6;i++)require(actual[0].id[i]==i,"tie order");
            for(const auto& r:actual)Runner::check(r);
        }
        printf("route equality rank=%d n=%d PASS\n",c.card,n);
        if(n==67)continue;
        int count=n==1?1200:40;
        for(int opt:{0,1,2,3,3,2,1,0}){
            c.sync();
            auto start=Resident::Clock::now();
            for(int k=0;k<count;k++)issue(opt,k%40,false);
            c.sync();
            double elapsed=std::chrono::duration<double>(Resident::Clock::now()-start).count();
            printf("route time rank=%d n=%d mode=%d us=%.2f\n",c.card,n,opt,elapsed*1.e6/count);
        }
    }
}
}
