"""CPU-only checks of the same decision code used by the GPU verifier."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class Draft(unittest.TestCase):
    def test_boundaries_and_rng(self):
        source = r"""
#include "sampled_draft.hpp"
#include <cassert>
#include <random>
using flash::SampledDraft;

int main(){
    for(int n=1;n<=5;++n)for(int match=0;match<=n;++match){
        int guesses[]={10,11,12,13,14};
        int calls=0;
        auto result=SampledDraft::verify({guesses,size_t(n)},[&](int i){
            assert(i==calls++);
            return i==match?42:10+i;
        });
        assert(calls==match+1 && result.accepted==match && result.next==42);
        if(match<n)guesses[match]=1;
        auto end=SampledDraft::verify({guesses,size_t(n)},[&](int i){
            return i==match?1:10+i;
        });
        assert(end.accepted==match && end.next==1);
    }
    std::mt19937_64 ref(77),trial(77);
    for(int i=0;i<512;++i){
        int guesses[]={7,7,7,7,7};
        auto draw=[](auto& rng){return std::generate_canonical<double,53>(rng)<.6?7:2;};
        auto r=SampledDraft::verify(guesses,[&](int){return draw(trial);});
        for(int j=0;j<r.accepted;++j)assert(draw(ref)==guesses[j]);
        assert(draw(ref)==r.next && ref==trial);
    }
    SampledDraft a,b;
    for(int i=0;i<16;++i){
        a.observe(50,32,0);
        b.observe(50,32,2);
    }
    for(int i=0;i<16;++i)assert(!a.ready() && b.ready());
    assert(a.ready());
}
"""
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "verify"
            src = Path(__file__).resolve().parents[1] / "src"
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++20", "-I", str(src),
                            "-x", "c++", "-", "-o", str(out)], input=source, text=True, check=True)
            subprocess.run([str(out)], check=True)
