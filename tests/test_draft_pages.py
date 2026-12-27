"""Exercise the draft cache and reused prompt storage without a GPU."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class DraftPages(unittest.TestCase):
    def test_read_failure_growth_and_query_lifetimes(self):
        source = r"""
#include "backup_pages.hpp"
#include <cassert>
#include <memory>
using namespace flash;
int main(){
    // Budget is shared between two ranks. A release drops the credit
    // to zero and subsequent prompts may rebuild the immutable prefix.
    constexpr size_t guard=14ull<<30,chunk=4096;
    assert(draft_room_limit(guard-1,0,chunk)==0);
    assert(draft_room_limit(guard+4*chunk-1,0,chunk)==0);
    assert(draft_room_limit(guard+4*chunk,0,chunk)==chunk);
    assert(draft_room_limit(guard,12*chunk,chunk)==11*chunk);
    assert(draft_room_limit(guard+8*chunk,12*chunk,chunk)==15*chunk);
    assert(draft_room_limit(guard+8*chunk,0,chunk)==3*chunk);
    assert(draft_room_limit(guard+130*chunk,0,chunk)==54*chunk);
    assert(draft_room_limit(guard,60*chunk,chunk)==54*chunk);

    size_t retained=0,written=0,calls=0;
    auto read=[&](size_t pos,size_t n){
        assert(pos==retained && n && n<=16);
        if(++calls==2)throw std::runtime_error("read");
    };
    try{
        fill_draft_prefix(retained,written,33,16,read);
        assert(false);
    }catch(const std::runtime_error&){}
    assert(retained==16 && written==16 && calls==2);
    fill_draft_prefix(retained,written,33,16,read);
    assert(retained==33 && written==33 && calls==4);
    fill_draft_prefix(retained,written,20,16,read);
    assert(retained==33 && written==33 && calls==4);
    written=49;
    fill_draft_prefix(retained,written,48,16,read);
    assert(retained==48 && written==49 && calls==5);

    struct Prompt { u16 *query,*partial,*peer; float *score; };
    for(size_t n:{1,7,128,2049}){
        // Space for the expert input is independent of the three later
        // arrays, including on a shorter last chunk.
        auto buf=std::make_unique_for_overwrite<u16[]>(n*16384);
        Prompt p{buf.get(),nullptr,nullptr,nullptr};
        reuse_prompt_query(p,n);
        assert(p.query==buf.get());
        assert(p.partial>=p.query+n*hidden);
        assert(p.peer>=p.partial+n*hidden);
        assert(reinterpret_cast<u16*>(p.score)>=p.peer+n*hidden);
        assert(uintptr_t(p.score)%alignof(float)==0);
        assert(reinterpret_cast<u16*>(p.score)+n*experts*2<=p.query+n*16384);
    }
}
"""
        src = Path(__file__).resolve().parents[1] / "src"
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "draft_pages"
            subprocess.run([os.environ.get("CXX", "clang++"), "-std=c++20", "-O2",
                            "-Wall", "-Wextra", "-Werror", "-I", str(src), "-x", "c++",
                            "-", "-o", str(out)], input=source, text=True, check=True)
            subprocess.run([out], check=True)
