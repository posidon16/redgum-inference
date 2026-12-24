"""Check the sampled verifier budget without any model files."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class SampledBudgetTest(unittest.TestCase):
    def test_conditional_width(self):
        source = r"""
#include "draft_guide.hpp"
#include "sampled_draft.hpp"
#include <cassert>
#include <limits>
#include <vector>
using flash::DraftGuide;
using flash::DraftPolicy;
using Engine=std::mt19937_64;
constexpr int blocks=256,stride=3*blocks,vocab=129280;

int main(){
    Engine generator(84791),input(7193);
    DraftPolicy policy,off;
    policy.configure("22,29.4,32.44,42.5,52.5,65.5,72.5");
    std::array<float,5*stride> data{};
    std::array<float,5> gap{};
    std::array<int,5> ids{};
    std::array<int,6> total{};
    for(float t:{.2f,.5f,.7f,1.f,1.3f})for(int j=0;j<256;j++){
        int cap=1+j%5;
        for(int i=0;i<5;i++){
            auto p=data.data()+i*stride;
            gap[i]=float(input()%21);
            for(int k=0;k<blocks;k++){
                p[k]=k?-gap[i]-float(k-1)*.125f:0.f;
                p[blocks+k]=p[k]-32.f;
                p[2*blocks+k]=10*k+i;
            }
            ids[i]=i;
        }
        DraftGuide guide{t,1.f,generator};
        auto prior=generator;
        auto eligible=std::span<const int>(ids).first(cap);
        auto rows=std::span<const float>(data).first(cap*stride);
        auto width=guide.width(policy,cap,gap.data(),1.5f,eligible,rows,stride,vocab);
        assert(width.guided && &width.costs(off,policy)==&policy);
        auto chosen=width.count;
        // Sum reach probabilities from scratch for every candidate length.
        int best=0;
        double reward=-1.e6;
        for(int n=1;n<=cap;n++){
            if(n>1 && gap[n-2]<1.5f)break;
            double survival=1,score=policy.cost[0]-policy.cost[n];
            Engine copy=prior;
            for(int k=0;k<n;k++){
                double u=std::generate_canonical<double,53>(copy);
                auto h=guide.hint(ids[k],rows.subspan(k*stride,stride),vocab,u,gap[k]);
                assert(h.peak>0 && h.adjusted>=h.peak && h.adjusted<=1);
                survival*=n==1?h.adjusted:h.peak;
                score+=policy.price*survival;
            }
            if(score>reward){reward=score;best=n;}
        }
        assert(chosen==best && chosen>=1 && chosen<=cap);
        ++total[chosen];
        assert(guide.width(off,cap,gap.data(),1.5f,eligible,rows,stride,vocab).count==cap);
        assert(guide.width(policy,0,gap.data(),1.5f,eligible,rows,stride,vocab).count==0);
        assert(guide.width(policy,cap,gap.data(),1.5f,eligible,rows.first(stride-1),stride,vocab).count==cap);
        for(auto alt:{DraftGuide{0,1,generator},DraftGuide{1,.9f,generator}}){
            auto fallback=alt.width(policy,cap,gap.data(),1.5f,eligible,rows,stride,vocab);
            assert(fallback.count==cap && !fallback.guided && &fallback.costs(off,policy)==&off);
        }
        if(cap>1){
            gap[0]=0;
            data[stride]=std::numeric_limits<float>::quiet_NaN();
            assert(guide.width(policy,cap,gap.data(),1.5f,eligible,rows,stride,vocab).count==1);
            data[0]=data[stride];
            assert(guide.width(policy,cap,gap.data(),1.5f,eligible,rows,stride,vocab).count==cap);
        }
        assert(prior==generator);
        generator();
    }
    for(int k=1;k<=5;k++)assert(total[k]>0);
    DraftPolicy ordinary;
    ordinary.configure("22,32.67,38.15,48.06,59.43,70.57,75.76");
    // Same 16 groups with two accepted guesses. Only the unguided
    // price is over budget, even when the chosen counts coincide.
    for(bool guided:{false,true}){
        flash::SampledDraft state;
        DraftGuide::Width block{1,guided};
        const auto& costs=block.costs(ordinary,policy).cost;
        for(int i=0;i<16;i++)state.observe(costs[block.count],costs[0],i<2);
        for(int i=0;i<16;i++)assert(state.ready()==guided);
        assert(state.ready());
    }
    for(int room=2;room<=16;room++){
        int cap=DraftPolicy::budget(flash256::capacity-room,room-1,true);
        assert((!cap || room>=5) && cap+1<=room-1);
    }
}
"""
        src = Path(__file__).resolve().parents[1] / "src"
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "sampled_budget"
            subprocess.run([os.environ.get("CXX", "clang++"), "-std=c++20", "-O3",
                            "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                            "-I", str(src), "-x", "c++", "-", "-o", str(out)],
                           input=source, text=True, check=True)
            subprocess.run([out], check=True)
