"""Verify the proposal hint in isolation from the worker and the GPUs."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class DraftGuideTest(unittest.TestCase):
    def test_request_draw_and_verification(self):
        source = r"""
#include "draft_guide.hpp"
#include "sampled_draft.hpp"
#include <cassert>
#include <limits>
#include <numeric>
#include <vector>

using flash::DraftGuide;
using flash::SampledDraft;
using Generator=std::mt19937_64;
constexpr int blocks=256,vocab=129280;
using Peaks=std::array<float,3*blocks>;

// Independent full sort with probabilities normalized before accumulation.
int reference(const Peaks& p,double temp,Generator copy){
    std::vector<std::pair<double,int>> v;
    for(int j=0;j<blocks;j++)v.emplace_back(-p[j],int(p[2*blocks+j]));
    std::sort(v.begin(),v.end());
    v.resize(8);
    double peak=v.front().first,z=0;
    for(auto& [score,id]:v)z+=(score=std::exp((peak-score)/temp));
    std::sort(v.begin(),v.end(),[](auto a,auto b){return a.second<b.second;});
    double u=std::generate_canonical<double,53>(copy);
    auto smooth=[&](double t){
        return 1./(1.+std::exp((u-t)*1.7/(.6*std::sqrt(u*(1.-u)+.01))));
    };
    int result=-1;
    double best=-1,cumulative=0;
    for(auto [weight,id]:v){
        double lo=smooth(cumulative);
        cumulative+=weight/z;
        double area=smooth(cumulative)-lo;
        if(area>best){best=area;result=id;}
    }
    return result;
}

int main(){
    Generator rng(88001),scores(7319),plain=rng;
    Peaks p{};
    int changed=0;
    std::array<int,blocks> ids{};
    std::iota(ids.begin(),ids.end(),0);
    for(float t:{.2f,.5f,.7f,1.f,2.f})for(int step=0;step<400;step++){
        std::shuffle(ids.begin(),ids.end(),scores);
        int first=0;
        for(int j=0;j<blocks;j++){
            p[j]=step%13?float(scores()%1000)*.01f:1.f;
            p[blocks+j]=p[j]-.1f;
            p[2*blocks+j]=float(128*ids[j]+17);
            if(p[j]>p[first] || (p[j]==p[first] && ids[j]<ids[first]))first=j;
        }
        int best=int(p[2*blocks+first]);
        DraftGuide guide{t,1,rng};
        int guess=guide.guess(best,p,vocab);
        assert(guess==reference(p,t,rng));
        changed+=guess!=best;
        assert(guide.guess(best,p,vocab)==guess && rng==plain);
        assert((DraftGuide{0,1,rng}.guess(best,p,vocab)==best));
        assert((DraftGuide{t,.9f,rng}.guess(best,p,vocab)==best));
        assert(guide.guess(best,{},vocab)==best && rng==plain);

        // The target can match, reject or stop. Whatever the guess,
        // each emitted token must consume exactly one real draw.
        auto draw=[&](Generator& g){
            double u=std::generate_canonical<double,53>(g);
            return u<.1?1:u<.6?best:29;
        };
        int proposal[]={guess};
        auto result=SampledDraft::verify(proposal,[&](int){return draw(rng);});
        if(result.accepted==1)assert(guess==draw(plain));
        assert(result.next==draw(plain) && rng==plain);
    }
    assert(changed>100);
    DraftGuide guide{1,1,rng};
    p.fill(0);
    p[0]=1;p[2*blocks]=vocab;
    assert(guide.guess(11,p,vocab)==11);
    p[0]=std::numeric_limits<float>::quiet_NaN();
    assert(guide.guess(11,p,vocab)==11 && rng==plain);
}
"""
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "draft_guide"
            src = Path(__file__).resolve().parents[1] / "src"
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++20", "-O2", "-I", str(src),
                            "-x", "c++", "-", "-o", str(out)], input=source, text=True, check=True)
            subprocess.run([str(out)], check=True)
