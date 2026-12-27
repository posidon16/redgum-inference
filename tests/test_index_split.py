"""Check 64-query tile ownership and first compressed positions without GPUs."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class IndexSplit(unittest.TestCase):
    def test_queries_and_transfer_limits(self):
        source = r"""
#include "index_split.hpp"
#include <cassert>
using flash::IndexSplit;
int main(){
    for(int n=1;n<=16384;n++){
        for(int start:{0,2,510,512,1022,1024,1026,8190,16382,16384,245760}){
            for(int layer:{2,8,14,20,24,28,32,36}){
                int ratio=layer<20?2:1;
                auto a=IndexSplit::slice(start,n,layer,0);
                auto b=IndexSplit::slice(start,n,layer,1);
                assert(a.begin==0 && a.end==b.begin && b.end==n);
                assert(a.end%64==0 && 2*a.end<=n+64 && 2*a.end>=n-64);
                int expected=std::clamp(513*ratio-start-1,0,n);
                assert(a.copy_begin==std::min(expected,a.end));
                assert(b.copy_begin==std::max(expected,b.begin));
                if(expected)assert((start+expected)/ratio<=512);
                if(expected<n)assert((start+expected+1)/ratio>512);
                assert(a.end-a.copy_begin+b.end-b.copy_begin==n-expected);
            }
        }
    }
}
"""
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            exe = str(Path(work)/'split')
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-Wall', '-Wextra', '-Werror',
                            '-I', str(root/'src'),
                            '-x', 'c++', '-', '-o', exe], input=source, text=True, check=True)
            subprocess.run([exe], check=True)
