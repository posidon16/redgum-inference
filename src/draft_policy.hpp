#pragma once
#include "context_size.h"
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
namespace flash {
// The draft offers at most five tokens. Estimate the amount of work a
// successful prefix would save versus committing the anchor alone. The
// target is always responsible for the actual acceptance decision.
struct DraftPolicy{
    double price=0;
    std::array<double,6> cost{};
    void configure(const char* spec){
        std::istringstream s(spec);
        auto read=[&](double& field){
            if(!(s>>field) || !std::isfinite(field) || field<=0 || field>1000)
                throw std::invalid_argument("invalid draft cost");
        };
        read(price);
        for(double& value:cost){
            char comma=0;
            if(!(s>>comma) || comma!=',')throw std::invalid_argument("missing draft cost");
            read(value);
        }
        if(!(s>>std::ws).eof())throw std::invalid_argument("extra draft costs");
    }
    // A grouped step emits one more token than it accepts from the
    // draft. The draft always computes all five positions, even when
    // fewer are eligible for target verification.
    static int budget(int pos,int remaining,bool tail){
        if(pos<=0 || pos>flash256::capacity-5 || remaining<(tail?2:6))return 0;
        return remaining<6?remaining-1:5;
    }
    // Two active clients share six rows. Each gets one anchor and at
    // most two guesses. Based on wanga10000's confidence thresholds.
    static int paired(const float* gap,float threshold,int cap,bool sampled){
        if(cap<0 || cap>2)throw std::invalid_argument("paired draft limit");
        auto margin=[&](int i){
            if(!std::isfinite(gap[i]) || gap[i]<0)throw std::runtime_error("invalid draft margin");
            return gap[i];
        };
        if(!cap || margin(0)<(sampled?2.2f:1.5f))return 0;
        // A stopped draft walk has no second score.
        if(cap==1 || gap[0]<threshold)return 1;
        return margin(1)>=(sampled?3.8f:2.5f)?2:1;
    }
    int choose(const float* margins,float threshold,int limit=5)const{
        if(limit<0 || limit>5)throw std::invalid_argument("draft candidate limit");
        double best=0,probability=1,value=0;
        int selected=0;
        for(int i=0;i<limit;i++){
            double g=margins[i];
            if(!std::isfinite(g) || g<0)throw std::runtime_error("invalid draft margin");
            if(!price){
                if(g<threshold)break;
                selected=i+1;
                continue;
            }
            // Calibrate first and subsequent conditional acceptance using
            // top-two gaps. Multiplying the probabilities allows rejection
            // of earlier rows to discount the benefit of later rows.
            probability/=1+std::exp((i?1.20:.86)-.65*g);
            value+=price*probability;
            double saved=value-(cost[i+1]-cost[0]);
            if(saved>best){best=saved;selected=i+1;}
            // The first weak candidate was scored. The draft walk skips
            // everything after it, so no later slot may be inspected.
            if(g<threshold)break;
        }
        return selected;
    }
};
}
