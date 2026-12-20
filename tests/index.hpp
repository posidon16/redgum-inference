#pragma once
#include "card.hpp"
#include <numeric>
#include <random>
namespace flash {
inline void check_index(Card& c){
    c.select();
    std::mt19937 random(199);
    ds::Index data{};
    auto top=[](const float* scores,int n,int k){
        std::vector<int> ids(n);
        std::iota(ids.begin(),ids.end(),0);
        std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](int i,int j){
            return scores[i]==scores[j]?i<j:scores[i]>scores[j];
        });
        ids.resize(k);
        std::sort(ids.begin(),ids.end());
        return ids;
    };
    int trials=0;
    for(int n:{513,514,889,1024,1025,4096,16384,16385,16500,32767,32768,32769,65535,65536,65537,131071,131072,131073,262135,262143,262144}){
        for(int mode=0;mode<4;mode++){
            for(int i=0;i<n;i++){
                data.scores[i]=mode==0?float(int(random()%50000)-25000)*.00012f:
                    mode==1?float(int(random()%17)-8):mode==2?0.f:float(-i);
            }
            c.put(c.idx,&data,1);
            ds::select_index(c.idx,n,20,c.stream);
            c.get(&data,c.idx,1);c.sync();
            auto want=top(data.scores,n,512);
            require(std::equal(want.begin(),want.end(),data.selected),"index selection");
            if(n>16384){
                const int count=(n+7)/8;
                std::vector<float> scores(count,-INFINITY);
                for(int i=0;i<n;i++)scores[i/8]=std::max(scores[i/8],data.scores[i]);
                scores.back()=INFINITY;
                auto ids=top(scores.data(),count,2048);
                std::vector<int> mask(count,0);
                for(int j:ids)mask[j]=1;
                for(int i=0;i<count;i++)require(((data.keep[i/8]>>(i%8))&1)==mask[i],"candidate set");
            }
            trials++;
        }
    }
    printf("rank=%d index tests=%d positions=513..262144 PASS\n",c.card,trials);
}
}

