"""Exercise the real temporary cache layout with CPU-only, sparsely touched pages."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Lending(unittest.TestCase):
    def test_physical_bounds_and_reset(self):
        source = r"""
#include "assist_store.hpp"
#include <cassert>
#include <memory>
#include <sys/mman.h>
using namespace flash;

int main(){
    for(int base:{0,128,8192,16384})for(int limit:{1,6,128})
        for(int end=32760;end<=32770;end++){
            int len=end-base-limit;
            int extent=((end+127)&~127)-base;
            assert(AssistStore::can_lend(base,extent,len,limit,false)==(end<=32762));
            assert(!AssistStore::can_lend(base,extent,len,limit,true));
        }
    // Even a short active request cannot lend another slot's retained rows.
    assert(!AssistStore::can_lend(8192,24704,80,80,false));
    assert(!AssistStore::can_lend(32768,128,0,0,false));
    assert(AssistStore::can_lend(8192,24576,0,0,false));

    constexpr size_t bytes=mx::Active::unit;
    struct Plane {u16* keys; u16* compressed;};
    struct Guard {u8 *lo,*hi;};
    std::vector<Guard> ranges;
    auto arena=std::make_unique<AssistStore>();
    Heat scores;
    for(int r=0;r<2;r++){
        Plane layer[layers]{};
        auto alloc=[](size_t n){
            auto p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
            assert(p!=MAP_FAILED);
            return static_cast<u8*>(p);
        };
        arena->add(r,alloc(bytes),bytes);
        for(int l:{2,8,14,20}){
            int ratio=l==20?1:2;
            auto plane=[&](int columns){
                size_t total=(flash256::capacity/ratio)*columns*sizeof(u16);
                size_t first=(32768/ratio)*columns*sizeof(u16);
                auto p=alloc(total+4096);
                p[first-1]=0x3a;p[total]=0x5d;
                ranges.push_back({p+first,p+total});
                return reinterpret_cast<u16*>(p);
            };
            layer[l]={plane(128),plane(512)};
        }
        arena->extend(r,layer);
    }
    arena->reset(&scores);
    assert(arena->size()==77);
    try { arena->staging(0);assert(false); } catch(const std::runtime_error&) {}
    for(int r=0;r<2;r++){
        for(int k=1;k<77;k++){
            auto p=arena->address(r,k);
            int found=0;
            for(int j=8*r;j<8*r+8;j++){
                const auto& a=ranges[j];
                auto offset=uintptr_t(p)-uintptr_t(a.lo);
                found+=offset<=size_t(a.hi-a.lo)-bytes;
            }
            assert(found==1);
            p[0]=p[bytes-1]=u8(k);
        }
    }
    for(auto a:ranges)assert(a.lo[-1]==0x3a && a.hi[0]==0x5d);
    arena->layer();
    for(int k=0;k<3;k++)assert(arena->place(k)>=0);
    arena->reset();
    assert(arena->size()==1 && !arena->present(1));
    for(int r=0;r<2;r++){
        auto staged=arena->staging(r);
        assert(staged.size()==76);
        for(int i=0;i<76;i++){
            assert(staged[i][0]==i+1 && staged[i][bytes-1]==i+1);
            staged[i][0]=staged[i][bytes-1]=0x87;
        }
    }
    for(auto a:ranges)assert(a.lo[-1]==0x3a && a.hi[0]==0x5d);
    try { arena->address(0,1);assert(false); } catch(const std::runtime_error&) {}
    arena->reset(&scores);
    assert(arena->size()==77 && !arena->present(2));
}
"""
        cxx = os.environ.get("CXX", "clang++")
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} unavailable")
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "lend"
            subprocess.run([cxx, "-std=c++20", "-O2", "-march=native", "-DFLASH_PACK_SCALES",
                            "-I", str(Path(__file__).resolve().parents[1]/"src"),
                            "-x", "c++", "-", "-o", str(exe)], input=source, text=True, check=True)
            subprocess.run([exe], check=True)
