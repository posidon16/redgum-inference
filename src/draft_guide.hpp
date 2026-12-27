#pragma once
#include "draft_policy.hpp"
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
    struct Hint {int choice; double peak=0,adjusted=0;};
    Hint hint(int best,std::span<const float> peaks,int vocab,double draw,float gap)const{
        struct Candidate {int id;double score,mass;};
        constexpr int count=8;
        if(!applicable() || peaks.size()%3 || peaks.size()<3*count)return {best};
        std::array<Candidate,count> likely{};
        int n=0;
        const size_t blocks=peaks.size()/3;
        for(size_t i=0;i<blocks;i++){
            float score=peaks[i];
            if(n==count && score<likely.back().score)continue;
            float token=peaks[2*blocks+i];
            if(!std::isfinite(score) || !(token>=0 && token<vocab && token==int(token)))return {best};
            int id=int(token),j=n;
            while(j && (score>likely[j-1].score || (score==likely[j-1].score && id<likely[j-1].id))){
                if(j<count)likely[j]=likely[j-1];
                --j;
            }
            if(j<count)likely[j]={id,score,0};
            if(n<count)++n;
        }
        if(n!=count || likely.front().id!=best)return {best};
        const double spread=std::min(12.,likely.front().score-likely.back().score);
        double total=0;
        for(auto& c:likely)total+=(c.mass=std::exp((c.score-likely.front().score)/temperature));
        std::sort(likely.begin(),likely.end(),[](const Candidate& a,const Candidate& b){return a.id<b.id;});

        // Estimate which interval contains the next target draw. Smooth
        // the endpoints to allow for draft error and missing probability
        // mass. The width is a heuristic and never changes target logits.
        const double width=.60*std::sqrt(draw*(1.-draw)+.01);
        auto cdf=[&](double x){return 1./(1.+std::exp((1.7/width)*(draw-x/total)));};
        double mass=0,lo=cdf(0),first=lo,highest=0,ordinary=0;
        int choice=best;
        for(const auto& c:likely){
            mass+=c.mass;
            double hi=cdf(mass);
            if(c.id==best)ordinary=hi-lo;
            if(hi-lo>highest){highest=hi-lo;choice=c.id;}
            lo=hi;
        }
        // Estimate the chance that a proposal survives the full draw.
        // These empirical coefficients are used only to price speculative
        // work. A larger separation from the next scores adds confidence.
        double base=-1.30-.8*std::abs(draw-.5)+.15*spread+
                    .15*std::max(0.,std::min(14.,double(gap))-2.5);
        auto confidence=[&](double area){
            double p=area/(lo-first);
            double odds=std::max(p,1.e-6)/std::max(1.-p,1.e-6);
            return 1./(1.+std::exp(-base-.31*std::clamp(std::log(odds),-6.,6.)));
        };
        return {choice,confidence(ordinary),confidence(highest)};
    }

    int guess(int best,std::span<const float> peaks,int vocab)const{
        auto copy=rng;
        return hint(best,peaks,vocab,std::generate_canonical<double,53>(copy),0).choice;
    }

    // A prefix of length j can only save work if all prior tokens match.
    // Longer paths depend on DSpark's first choice, so only the one-token
    // alternative can include the CDF-guided replacement.
    struct Width {
        int count;
        bool guided;
        const DraftPolicy& costs(const DraftPolicy& ordinary,const DraftPolicy& sampled)const{
            return guided?sampled:ordinary;
        }
    };
    Width width(const DraftPolicy& policy,int fallback,const float* margins,float threshold,
              std::span<const int> path,std::span<const float> peaks,int stride,int vocab)const{
        if(!applicable() || !policy.price || !fallback || path.empty() || path.size()>5 ||
           stride<=0 || peaks.size()/stride<path.size())return {fallback,false};
        auto copy=rng;
        double prefix=1,saved=0,best=0;
        int selected=1;
        for(size_t j=0;j<path.size();++j){
            if(j && margins[j-1]<threshold)break;
            if(!(margins[j]>=0 && std::isfinite(margins[j])))return {fallback,false};
            auto draw=std::generate_canonical<double,53>(copy);
            auto h=hint(path[j],peaks.subspan(j*stride,stride),vocab,draw,margins[j]);
            if(!h.peak)return {fallback,false};
            prefix*=h.peak;
            saved+=prefix;
            double gain=policy.price*(j?saved:h.adjusted)-(policy.cost[j+1]-policy.cost[0]);
            if(!j || gain>best){best=gain;selected=int(j)+1;}
        }
        return {selected,true};
    }
};
}
