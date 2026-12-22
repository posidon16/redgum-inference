"""Check the guarded CDF search against Redgum's scalar walk on x86."""
from pathlib import Path
import os
import platform
import subprocess
import tempfile
import unittest


@unittest.skipUnless(platform.machine() == "x86_64", "x86-64 sampler")
class SampleBlocks(unittest.TestCase):
    def test_intervals(self):
        source = r"""
#include "sample_blocks.hpp"
#include <cassert>
#include <limits>
#include <random>
#include <vector>

constexpr int half=64640;
static void check(const std::vector<float>& row,float temp,double draw,int& accepted,int& deferred){
    int best=int(std::max_element(row.begin(),row.end())-row.begin());
    auto fast=flash::sampled::locate(row.data(),row.data()+half,best,temp,draw);
    if(fast<0){++deferred;return;}
    ++accepted;
    double high=row[best],total=0;
    std::vector<double> p(2*half);
    for(int i=0;i<2*half;i++)total+=(p[i]=std::exp((row[i]-high)/temp));
    double u=draw*total;
    for(int j=0;j<2*half;j++){
        if((u-=p[j])<0){assert(j==fast);return;}
    }
    assert(fast==2*half-1);
}
int main(){
    std::mt19937_64 rng(410);
    std::normal_distribution<float> normal;
    std::vector<float> row(2*half);
    // Equal scores. An exact cut on a token or rank must use the slow path.
    for(int i:{0,1,127,128,half-1,half,half+1,2*half-1}){
        double cut=double(i)/(2*half);
        assert(flash::sampled::locate(row.data(),row.data()+half,0,1,cut)==-1);
        assert(flash::sampled::locate(row.data(),row.data()+half,0,1,(i+.5)/(2*half))==i);
    }
    int accepted=0,deferred=0;
    for(float t:{1.e-6f,.125f,.2f,.5f,.7f,1.f,2.f,4.f}){
        for(int kind=0;kind<7;kind++){
            for(int j=0;j<2*half;j++){
                if(kind==0)row[j]=0;
                if(kind==1)row[j]=normal(rng)*8;
                if(kind==2)row[j]=j%2?-3.4e38f:3.4e38f;
                if(kind==3)row[j]=j%128==0?0:-1000.f;
                if(kind==4)row[j]=-float(j%640)*t*.34657359f;
                if(kind==5)row[j]=1.e7f+normal(rng)*10;
                if(kind==6)row[j]=normal(rng);
            }
            for(double draw:{0.,std::nextafter(1.,0.),.5,.1,.75,.5-1e-9,.5+1e-9,
                             std::generate_canonical<double,53>(rng)})
                check(row,t,draw,accepted,deferred);
        }
    }
    assert(accepted>140 && deferred>60);
    // High dynamic range, an unambiguous draw and a rank boundary
    // between two dominant scores. Exercise both signs of tiny values.
    for(float t:{.125f,.7f,1.f,2.f}){
        for(int i=0;i<2*half;i++)
            row[i]=i%2?-std::numeric_limits<float>::denorm_min():0.f;
        row[half-1]=row[half]=48*t;
        int peak=half-1;
        auto a=row.data(),b=a+half;
        double prefix[flash::sampled::blocks];
        double z=flash::sampled::scan8<false>(a,b,row[peak],t,prefix);
        assert(flash::sampled::interval(a,b,row[peak],t,.5,prefix,z,4e-5*z)==-1);
        assert(flash::sampled::locate(a,b,peak,t,.5)==-1);
        for(double q:{.49999,.50001,.5-1.e-13,.5+1.e-13})check(row,t,q,accepted,deferred);
        assert(flash::sampled::locate(a,b,peak,t,.25)==half-1);
        assert(flash::sampled::locate(a,b,peak,t,.75)==half);
    }
    auto mode=_mm_getcsr();
    _MM_SET_ROUNDING_MODE(_MM_ROUND_DOWN);
    assert(flash::sampled::locate(row.data(),row.data()+half,half-1,1.f,.25)==-1);
    _mm_setcsr(mode);
}
"""
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "sample_blocks"
            src = Path(__file__).resolve().parents[1] / "src"
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++20", "-O3", "-ffp-contract=off",
                            "-mavx2", "-mfma", "-I", str(src), "-x", "c++", "-", "-o", str(out)],
                           input=source, text=True, check=True)
            subprocess.run([str(out)], check=True)
