"""Check exact retained mass, ties and fallback at the top-p boundary."""
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest


@unittest.skipUnless(platform.machine() == "x86_64", "x86-64 sampler")
class SampleNucleus(unittest.TestCase):
    def test_sorted_draws(self):
        source = r"""
#include "nucleus.hpp"
#include <cassert>
#include <array>
#include <random>
#include <vector>

constexpr int side=flash::sampled::side;

int main(){
    std::vector<float> row(2*side,-100);
    auto fast=[&](float t,float p,double draw){
        int best=std::max_element(row.begin(),row.end())-row.begin();
        return flash::sampled::nucleus(row.data(),row.data()+side,best,t,p,draw);
    };
    row[side+47]=1;
    assert(fast(1,.95f,.8)==side+47);
    assert(fast(.001f,.95f,.1)==-1);
    assert(fast(1,1,.3)==-1);
    assert(fast(1,.99999f,.3)==-1);
    row[side-1]=1;
    assert(fast(1,.5f,.5)==-1);
    assert(fast(1,.8f,.25)==side-1);
    assert(fast(1,.8f,.5)==side+47);
    auto csr=_mm_getcsr();
    _mm_setcsr((csr&~_MM_ROUND_MASK)|_MM_ROUND_DOWN);
    assert(fast(1,.8f,.5)==-1);
    _mm_setcsr(csr);
    // A rounded tie must use the lower ID even if the peak is later.
    row[side-1]=-1.e-19f;
    row[side+47]=0;
    assert(fast(1,.35f,.99)==side-1);
    std::fill_n(row.begin(),513,0);
    assert(fast(1,.95f,.2)==-1);

    std::mt19937_64 gen(5087);
    int fast_count=0,deferred=0;
    for(int trial=0;trial<100;trial++){
        float t=std::array<float,5>{.125f,.2f,.7f,1.f,2.f}[trial%5];
        std::fill(row.begin(),row.end(),-90);
        for(int i=0;i<=trial*3;i++)row[gen()%row.size()]=-.025f*t*(gen()%460);
        double high=*std::max_element(row.begin(),row.end()),total=0;
        std::vector<double> mass(row.size());
        std::vector<int> id(row.size());
        for(size_t i=0;i<row.size();i++){
            total+=(mass[i]=std::exp((row[i]-high)/t));
            id[i]=int(i);
        }
        std::sort(id.begin(),id.end(),[&](int a,int b){
            return mass[a]==mass[b]?a<b:mass[a]>mass[b];
        });
        float boundary=mass[id[0]]/total;
        for(float p:{.1f,.5f,.95f,.99f,boundary,std::nextafter(boundary,0.f)}){
            double sum=0;
            int end=0;
            while(end<int(id.size()) && sum<p*total)sum+=mass[id[end++]];
            for(double draw:{0.,.5,std::generate_canonical<double,53>(gen),std::nextafter(1.,0.)}){
                int result=fast(t,p,draw);
                if(result<0){deferred++;continue;}
                double u=sum*draw;
                int k=0;
                while(k<end-1 && (u-=mass[id[k]])>=0)k++;
                assert(result==id[k]);
                fast_count++;
            }
        }
    }
    assert(fast_count>1000 && deferred>200);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / 'nucleus')
            root = Path(__file__).resolve().parents[1]
            subprocess.run([os.environ.get('CXX', 'clang++'), '-std=c++20', '-O3',
                            '-march=znver2', '-ffp-contract=off', '-I', str(root / 'src'),
                            '-x', 'c++', '-', '-o', exe], input=source, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
