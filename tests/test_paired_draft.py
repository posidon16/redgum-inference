"""No weights or accelerator needed for the paired drafting rules."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class PairedDraftTest(unittest.TestCase):
    def test_gaps_limits_and_independent_draws(self):
        source = r"""
#include "draft_policy.hpp"
#include "sampled_draft.hpp"
#include <array>
#include <cassert>
#include <random>
using namespace flash;
int main(){
    using P=DraftPolicy;
    float high[]{2.2f,3.8f},greedy[]{1.5f,2.5f},first[]{3.0f};
    assert(P::paired(nullptr,0,0,true)==0);
    assert(P::paired(high,0,2,true)==2);
    assert(P::paired(high,0,1,true)==1);
    assert(P::paired(first,0,1,true)==1);
    assert(P::paired(first,4,2,true)==1); // no second score after a stopped walk
    assert(P::paired(greedy,0,2,false)==2);
    assert(P::paired(greedy,0,2,true)==0);
    high[1]=3.79f;
    assert(P::paired(high,0,2,true)==1);
    high[0]=2.19f;
    assert(P::paired(high,0,2,true)==0);
    assert(P::paired(high,0,2,false)==2);
    for(float x:{-1.f,NAN,INFINITY}){
        float bad[]={x,5},next[]={5,x};
        assert(P::paired(next,6,2,true)==1);
        for(auto gaps:{bad,next}){
            bool invalid=false;
            try{P::paired(gaps,0,2,true);}catch(const std::runtime_error&){invalid=true;}
            assert(invalid);
        }
    }
    for(int cap:{-1,3}){
        bool caught=false;
        try{P::paired(high,0,cap,true);}catch(const std::invalid_argument&){caught=true;}
        assert(caught);
    }
    for(int a=1;a<=3;a++)for(int b=1;b<=3;b++){
        // A sampled suffix can be rejected in either row. Draw the
        // second client first and check that no bonus draw crosses over.
        for(int left=0;left<2*a;left++)for(int right=0;right<2*b;right++){
            int widths[2]={a,b},offsets[2]={0,a},events[2]={left,right};
            std::array<int,6> ids{},top{};
            std::mt19937_64 rng[2];
            rng[0].seed(194);rng[1].seed(482);
            for(int id:{1,0}){
                int base=offsets[id],n=widths[id],end=events[id]/2;
                int terminal=events[id]%2?1:866;
                auto ref=rng[id];
                for(int k=1;k<n;k++)ids[base+k]=int(ref()%500)+2;
                ref=rng[id];
                for(int k=0;k<=end;k++)ref();
                int draws=0;
                auto result=SampledDraft::verify(std::span<const int>(ids).subspan(base+1,n-1),
                    [&](int k){
                        assert(k==draws++ && k<n);
                        int candidate=int(rng[id]()%500)+2;
                        return top[base+k]=k==end?terminal:candidate;
                    });
                assert(result.accepted==end && result.next==terminal);
                assert(rng[id]==ref && draws==end+1);
            }
            for(int k=0;k<a+b;k++){
                int id=k<a?0:1;
                assert((top[k]!=0)==(k-offsets[id]<=events[id]/2));
            }
        }
    }
}
"""
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "paired"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2",
                            "-I", str(root / "src"), "-x", "c++", "-", "-o", str(target)],
                           input=source, text=True, check=True)
            subprocess.run([str(target)], check=True)


if __name__ == "__main__":
    unittest.main()
