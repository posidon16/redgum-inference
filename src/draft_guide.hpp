#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <span>

namespace flash {
// Only a hint for the next DSpark proposal. Target verification still
// samples its complete distribution and owns the request's RNG.
struct DraftGuide {
    float temperature,top_p;
    const std::mt19937_64& rng;

    // Top-p sampling uses a different ordering from the token-ID CDF.
    bool applicable()const{return temperature>0 && top_p==1;}

    // Each block in the first reduction leaves its best score, second
    // score and winning token in three consecutive planes. No extra
    // vocabulary pass is needed. This short list is intentionally
    // approximate, since it contains just one token per block.
    int guess(int best,std::span<const float> peaks,int vocab)const{
        struct Candidate {int id;double score,mass;};
        constexpr int count=8;
        if(!applicable() || peaks.size()%3 || peaks.size()<3*count)return best;
        std::array<Candidate,count> likely{};
        int n=0;
        const size_t blocks=peaks.size()/3;
        for(size_t i=0;i<blocks;i++){
            float score=peaks[i];
            if(n==count && score<likely.back().score)continue;
            float token=peaks[2*blocks+i];
            if(!std::isfinite(score) || !(token>=0 && token<vocab && token==int(token)))return best;
            int id=int(token),j=n;
            while(j && (score>likely[j-1].score || (score==likely[j-1].score && id<likely[j-1].id))){
                if(j<count)likely[j]=likely[j-1];
                --j;
            }
            if(j<count)likely[j]={id,score,0};
            if(n<count)++n;
        }
        if(n!=count || likely.front().id!=best)return best;
        double total=0;
        for(auto& c:likely)total+=(c.mass=std::exp((c.score-likely.front().score)/temperature));
        std::sort(likely.begin(),likely.end(),[](const Candidate& a,const Candidate& b){return a.id<b.id;});

        // Estimate which interval contains the next target draw. Smooth
        // the endpoints to allow for draft error and missing probability
        // mass. The width is a heuristic and never changes target logits.
        auto copy=rng;
        const double draw=std::generate_canonical<double,53>(copy);
        const double width=.60*std::sqrt(draw*(1.-draw)+.01);
        auto cdf=[&](double x){return 1./(1.+std::exp((1.7/width)*(draw-x/total)));};
        double mass=0,lo=cdf(0),highest=0;
        int choice=best;
        for(const auto& c:likely){
            mass+=c.mass;
            double hi=cdf(mass);
            if(hi-lo>highest){highest=hi-lo;choice=c.id;}
            lo=hi;
        }
        return choice;
    }
};
}
