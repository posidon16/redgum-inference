"""Exercise the actual two-phase host jobs when the reference CPUs are available."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class EarlyRowsTest(unittest.TestCase):
    def test_readahead_and_cancellation(self):
        required = {node * 12 + k for node in (0, 1) for k in (0, 3, 6, 9, 1, 4, 7)}
        if not hasattr(os, 'sched_getaffinity') or not required <= os.sched_getaffinity(0):
            self.skipTest('Reference CPU layout unavailable')
        if 'avx2' not in Path('/proc/cpuinfo').read_text():
            self.skipTest('AVX2 unavailable')
        compiler = shutil.which(os.environ.get('CXX', 'clang++'))
        if not compiler:
            self.skipTest('No host compiler')
        root = Path(__file__).resolve().parents[1]
        source = r"""
#include "team.hpp"
#include <array>
#include <cassert>
#include <memory>
#include <random>
#include <vector>
using namespace flash;

int main(){
    using L=mx::Active;
    std::mt19937 rng(93261);
    std::vector<u8> pool(L::unit*4);
    for(auto& c:pool)c=rng();
    const u8* bank[4];
    for(int i=0;i<4;i++){
        auto w=pool.data()+i*L::unit;
        for(int j=0;j<hidden;j++){
            auto p=w+2*L::matrix+j*L::down+L::tile;
            for(int k=0;k<4;k++)p[k]=112+rng()%16;
        }
        bank[i]=w;
    }
    std::array<float,65536> lut;
    std::array<u16,hidden> a,b;
    for(auto& v:lut)v=(int(rng()%401)-200)*.01f;
    for(auto p:{&a,&b})for(auto& v:*p)v=bf((int(rng()%201)-100)*.01f);
    auto team=std::make_unique<Team>(0,14,lut.data(),7);
    team->configure_pairs(7);
    team->set_spins(32);
    const u16* inputs[]={a.data(),b.data(),a.data(),b.data()};
    const u8* wrong[]={bank[3],bank[3],bank[3]};
    for(int i=0;i<96;i++){
        int n=1+i%4;
        const u8* jobs[]={bank[0],bank[i%3==0?0:1],bank[2],bank[1]};
        int rows=hidden;
        if((n==2 || n==3) && i%5!=0)
            rows=i%3==0?0:n==2?PartialDown::two:PartialDown::three;
        team->submit_rows(n,jobs,inputs,nullptr,rows);
        team->drain();
        std::array<std::array<u16,hidden>,4> original;
        std::array<std::array<u16,mid>,4> gates;
        for(int t=0;t<n;t++){
            std::copy_n(team->act(t),mid,gates[t].data());
            std::copy_n(team->y(t),rows,original[t].data());
        }
        // Some workers may have parked before a hint, a result, or
        // a cancellation. The producer may skip either kind of hint.
        team->read_ahead(3,wrong);
        if(i%5==0)std::this_thread::sleep_for(std::chrono::microseconds(450));
        if(i%3==0)team->arm();
        if(i%2==0)team->disarm();
        else team->drain();
        if(i%5==2){
            team->read_ahead(1,wrong);
            const u8* bad[]={nullptr};
            bool rejected=false;
            try{team->submit_rows(1,bad,inputs);}
            catch(const std::runtime_error&){rejected=true;}
            assert(rejected);
            team->drain();
        }
        if(i%3)team->read_ahead(n,jobs);
        else team->read_ahead(3,wrong);
        if(i%4==1)std::this_thread::sleep_for(std::chrono::microseconds(350));
        if(i%2)team->arm();
        team->submit_rows(n,jobs,inputs,nullptr,rows);
        team->gate_done();
        for(int t=0;t<n;t++)
            assert(std::equal(gates[t].begin(),gates[t].end(),team->act(t)));
        team->drain();
        for(int t=0;t<n;t++)
            assert(std::equal(original[t].begin(),original[t].begin()+rows,team->y(t)));
    }
    // A known prompt slice can schedule all six experts for six
    // tokens. Interleave the destination rows to detect adjacent writes.
    constexpr int capacity=6*chosen;
    const u16* batch[capacity];
    const u8* experts_for_row[capacity];
    u16* out[capacity];
    std::vector<u16> mapped(2*capacity*hidden),expected(capacity*hidden);
    for(int j=0;j<capacity;j++){
        batch[j]=inputs[j%4];
        experts_for_row[j]=bank[(j/2)%4];
        out[j]=mapped.data()+2*j*hidden;
    }
    for(int n:{6,17,31,capacity}){
        std::fill(mapped.begin(),mapped.end(),0xface);
        team->submit_rows(n,experts_for_row,batch);
        team->drain();
        for(int j=0;j<n;j++)std::copy_n(team->y(j),hidden,expected.data()+j*hidden);
        team->arm();
        team->submit_rows(n,experts_for_row,batch,out);
        team->drain();
        for(int j=0;j<n;j++){
            assert(std::equal(out[j],out[j]+hidden,expected.data()+j*hidden));
            assert(std::all_of(out[j]+hidden,out[j]+2*hidden,[](u16 v){return v==0xface;}));
        }
        for(int j=n;j<capacity;j++)assert(*out[j]==0xface);
    }
    // Destroying a team with a pending prediction must also release sleepers.
    team->read_ahead(1,wrong);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / 'early_rows')
            subprocess.run([compiler, '-std=c++20', '-O3', '-ffp-contract=off',
                            '-pthread', '-march=znver2', '-DFLASH_PAIR_ROWS=1',
                            '-DFLASH_PACK_SCALES=1', '-I', str(root / 'src'),
                            '-x', 'c++', '-', '-o', exe], input=source, text=True, check=True)
            subprocess.run([exe], env=dict(os.environ, DS_WEIGHTED_ROWS='1'),
                           check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
