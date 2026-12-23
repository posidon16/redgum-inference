"""Check every output bit for the guarded CPU expert projection."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest


class ScaledExpertTest(unittest.TestCase):
    @unittest.skipUnless(platform.machine() in ('x86_64', 'AMD64'), "AVX2 CPU test")
    def test_range_and_accumulation(self):
        if Path('/proc/cpuinfo').exists():
            flags = Path('/proc/cpuinfo').read_text().splitlines()
            features = next((s.split() for s in flags if s.startswith("flags")), [])
            if 'avx2' not in features or 'fma' not in features:
                self.skipTest("AVX2 and FMA required")
        cxx = os.environ.get('CXX', 'clang++')
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} is unavailable")
        root = Path(__file__).resolve().parents[1]
        source = r"""
#include "expert.hpp"
#include <array>
#include <cassert>
#include <random>
using namespace flash;

template<int K> void check(std::mt19937& rng){
    constexpr int stride=K==hidden?mx::Active::gate:mx::Active::down;
    std::array<u8,2*stride+1> data;
    std::array<u16,K> values;
    Input<K> reference,fast;
    for(int trial=0;trial<64;trial++){
        for(int i=0;i<K;i++){
            int e=32+rng()%183,m=rng()&127;
            switch(trial%8){
                case 0:e=32;break;
                case 1:e=214;break;
                case 2:e=120+rng()%14;break;
                case 3:e=m=0;break;
                case 4:e=32+(trial*3)%183;break;
                case 5:e=(i==K-1?31:120);break;
                case 6:e=(i==1?215:132);break;
                case 7:if(i==7){e=0;m=1;}break;
            }
            values[i]=(rng()&32768)|(e<<7)|m;
        }
        reference.set(values.data());
        fast.set(values.data());
        assert(fast.scaled==(trial%8<5));
        reference.scaled=false;
        for(int sample=0;sample<32;sample++){
            auto p=data.data()+(sample&1);
            for(int i=0;i<2*stride;i++)p[i]=rng();
            for(int row=0;row<2;row++){
                auto w=p+row*stride;
                if(sample<16)
                    for(int j=0;j<K/1024;j++)std::memset(w+j*mx::Active::tile,sample*17,16);
                if constexpr(K==mid)
                    for(int j=0;j<4;j++)w[mx::Active::tile+j]=110+rng()%20;
                auto a=std::bit_cast<u32>(dot(w,reference));
                auto b=std::bit_cast<u32>(dot(w,fast));
                assert(a==b);
            }
            if constexpr(K==mid){
                u16 a[2],b[2];
                down_pair(p,reference,a);down_pair(p,fast,b);
                assert(a[0]==b[0] && a[1]==b[1]);
            }
        }
    }
}
int main(){
    std::mt19937 rng(528720);
    for(unsigned mode:{0x1f80,0x9fc0}){
        _mm_setcsr(mode);
        check<hidden>(rng);
        check<mid>(rng);
    }
}
"""
        with tempfile.TemporaryDirectory() as scratch:
            exe = str(Path(scratch) / 'projection')
            subprocess.run([cxx, '-std=c++20', '-mavx2', '-mfma', '-O3',
                            '-ffp-contract=off', '-DFLASH_PACK_SCALES=1',
                            '-I', str(root / 'src'), '-x', 'c++', '-',
                            '-o', exe], input=source, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == '__main__':
    unittest.main()
