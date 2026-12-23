"""CPU checks for the verifier's read-only expert hints."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ExpertReadsTest(unittest.TestCase):
    def test_residency_margin_and_duplicates(self):
        cxx = os.environ.get('CXX', 'clang++')
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} unavailable")
        root = Path(__file__).resolve().parents[1]
        source = r"""
#include "expert_reads.hpp"
#include <array>
#include <cassert>
#include <memory>
#include <limits>
using namespace flash;
constexpr int layer=8,base=layer*experts;
struct Transfers {
    int extra_slot(int id,int ready)const{
        return ready && id==base+3 ? 0:-1;
    }
};
struct Source {
    struct Bank {u8* base;};
    struct Priority {float priority(int id)const{return float(id);}} heat;
    int available()const{return 1;}
    Transfers transfer;
    const Transfers* transfers=&transfer;
    Bank pool[2];
    int loc[layers*experts]{};
};
struct Cache {
    bool present(int id)const{return id==base+2;}
};
int main(){
    constexpr size_t bytes=mx::Active::unit;
    auto buf=std::make_unique_for_overwrite<u8[]>(12*bytes);
    Source s{};
    s.pool[0].base=buf.get();s.pool[1].base=buf.get()+6*bytes;
    Cache cache;
    std::array<float,2*experts> scores{};
    ExpertReads reads;
    auto use=[&](){reads.select(s,cache,layer,2,scores.data());};
    auto check=[&](int j,int slot){
        for(int rank=0;rank<2;rank++)assert(reads.weights[rank][j]==s.pool[rank].base+slot*bytes);
    };
    for(int k=0;k<6;k++)scores[k]=1.0f+k;
    for(int k=0;k<6;k++)scores[experts+10+k]=2.f;
    use();assert(reads.count==0);
    for(int j:{0,2,3})s.loc[base+j]=~j;
    use();assert(reads.count==0);
    s.loc[base+1]=~1;
    use();assert(reads.count==2);check(0,1);check(1,0);
    scores[0]=.04f;
    use();assert(reads.count==1);check(0,1);
    scores[0]=1.f;
    s.loc[base+4]=~4;s.loc[base+5]=~5;
    // Four misses would cause the highest-priority one to upload.
    use();assert(reads.count==3);check(0,4);check(1,1);check(2,0);
    // A repeat is the preferred upload even when it has lower priority.
    scores[experts]=3.f;
    use();assert(reads.count==3);check(0,5);check(1,4);check(2,1);
    // Even on a stale or nonfinite prediction these hints are optional.
    scores.fill(-std::numeric_limits<float>::infinity());
    use();assert(reads.count==0);
    bool rejected=false;
    try{reads.select(s,cache,layer,5,scores.data());}
    catch(const std::runtime_error&){rejected=true;}
    assert(rejected);
}
"""
        with tempfile.TemporaryDirectory() as scratch:
            exe = str(Path(scratch) / 'expert_reads')
            subprocess.run([cxx, '-std=c++20', '-O2', '-DFLASH_PACK_SCALES=1',
                            '-I', str(root / 'src'), '-x', 'c++', '-', '-o', exe],
                           input=source, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == '__main__':
    unittest.main()
