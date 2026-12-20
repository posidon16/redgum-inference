#pragma once
#include "short_model.hpp"
#include <random>
struct History{
    std::vector<u16> past;
    std::vector<float> half;
    History():past(32768*512),half(1024){
        std::mt19937 rng(119);
        for(auto& x:past)x=bf((int(rng()%1024)-512)*.001f);
        for(auto& x:half)x=(int(rng()%1024)-512)*.001f;
    }
    void reset(Runner& run,int start,bool first=false){
        run.tokens.clear();
        for(int t=0;t<start;t++)run.tokens.push_back(phrase[t%steps]);
        run.both([&](int r){
            auto& c=*run.c[r];c.select();
            for(auto& l:c.layer){
                c.put(l.ring,past.data()+l.index*512,128*512);
                if(l.compressor){
                    c.put(l.pair,half.data(),1024);
                    if(first){
                        int rows=l.index==20?32768:16384;
                        c.put(l.compressed,past.data(),rows*512);
                        c.put(l.keys,past.data(),rows*128);
                    }
                }
            }
        });
    }
};

