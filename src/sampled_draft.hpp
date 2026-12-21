#pragma once
#include <span>

namespace flash {

// A deterministic draft is a guess at the next draw. Draw in target order
// and stop at the first disagreement or EOS. The last draw is always emitted
// but only the anchor and matching prefix become committed input rows.
struct SampledDraft {
    struct Result { int accepted, next; };

    template<class Draw>
    static Result verify(std::span<const int> guesses,Draw draw){
        for(int k=0;;++k){
            int next=draw(k);
            if(next==1 || k==int(guesses.size()) || guesses[k]!=next)return {k,next};
        }
    }

    // Use the configured per-width cost estimates, not wall time, so a
    // neighbouring request cannot affect the decision. Periodically retry
    // when a low-acceptance stretch makes drafting costlier than plain draws.
    int groups=0,pause=0;
    double excess=0;
    bool ready(){
        if(!pause)return true;
        --pause;
        return false;
    }
    void observe(double group_cost,double token_cost,int accepted){
        if(token_cost<=0 || group_cost<=0)return;
        excess+=group_cost-token_cost*(1+accepted);
        if(++groups==16){
            if(excess>0)pause=16;
            groups=0;
            excess=0;
        }
    }
};

}
