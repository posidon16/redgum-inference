"""Check proposal vocabulary selection, reuse and request isolation without a GPU."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class ShortlistTest(unittest.TestCase):
    def test_per_request_indices(self):
        source = r"""
#include "draft_shortlist.hpp"
#include <cassert>
#include <limits>
#include <numeric>
#include <random>

constexpr int half=64640, rows=32768;
using List=flash::DraftShortlist<rows>;
struct Block {
    std::vector<float> data=std::vector<float>(2*half);
    uint64_t score_epoch=0;
    int reads=0,limit=0;
    const float* logits(int rank,int slot){
        assert(rank>=0 && rank<2 && slot>=0 && slot<limit);
        ++reads;
        return data.data()+rank*half;
    }
};
bool add(Block& b,List& s,int count){
    b.limit=count;
    s.record(++b.score_epoch,count);
    int before=b.reads;
    bool ready=s.prepare(b);
    assert(b.reads==before+count*2);
    return ready;
}

int main(){
    Block b;
    std::mt19937 rng(872);
    std::vector<int> indices(2*rows+2,-1),expected;
    auto* upload=indices.data()+1;
    uint64_t generation=0;
    List first;
    for(int i=0;i<10;i++){
        // The same row repeated for all positions makes the independent
        // exact oracle just a stable sort by logit and original token ID.
        for(auto& v:b.data)
            v=i==0?0:i==1?-91:i==2?float(rng()%4):i==3?float(rng()%2)*1.e-8f:float(rng()%20000)-10000.f;
        if(i==4){b.data[half-1]=1.e7f;b.data[2*half-1]=1.e7f;}
        expected.clear();
        for(int r=0;r<2;r++){
            std::vector<int> ids(half);
            std::iota(ids.begin(),ids.end(),r*half);
            std::stable_sort(ids.begin(),ids.end(),[&](int x,int y){return b.data[x]>b.data[y];});
            std::sort(ids.begin(),ids.begin()+rows);
            expected.insert(expected.end(),ids.begin(),ids.begin()+rows);
        }
        List list;
        assert(!list.stage(upload,generation));
        assert(!add(b,list,6));
        assert(!add(b,list,5));
        assert(!add(b,list,4));
        assert(add(b,list,1));
        assert(list.stage(upload,generation));
        assert(!list.stage(upload,generation));
        assert(std::equal(expected.begin(),expected.end(),upload));
        assert(indices.front()==-1 && indices.back()==-1);

        // Replaced scratch belongs to a different client. No reads.
        list.record(b.score_epoch,6);
        b.limit=0;
        ++b.score_epoch;
        assert(list.prepare(b));
        for(int j=0;j<5;j++)assert(add(b,list,6));
        assert(add(b,list,1) && !list.stage(upload,generation));
        assert(add(b,list,1) && list.stage(upload,generation));
        if(!i)first=std::move(list);
        else{
            assert(first.stage(upload,generation));
            for(int r=0;r<2;r++)for(int j=0;j<rows;j++)assert(upload[r*rows+j]==r*half+j);
            assert(list.stage(upload,generation));
            assert(std::equal(expected.begin(),expected.end(),upload));
        }
    }
    b.data[0]=std::numeric_limits<float>::infinity();
    assert(!add(b,first,1));
    b.data[0]=std::numeric_limits<float>::quiet_NaN();
    assert(!add(b,first,1));
}
"""
        src = Path(__file__).resolve().parents[1] / "src"
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "draft_shortlist"
            subprocess.run([os.environ.get("CXX", "clang++"), "-std=c++20", "-O3",
                            "-Wall", "-Wextra", "-Werror", "-mavx2", "-mfma", "-ffp-contract=off",
                            "-I", str(src), "-x", "c++", "-", "-o", str(out)],
                           input=source, text=True, check=True)
            subprocess.run([out], check=True)
