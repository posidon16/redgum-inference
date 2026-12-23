"""Verify temperature checks without interacting with a physical drive."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class ForegroundChecks(unittest.TestCase):
    def test_deadline_temperature_and_cancel(self):
        source = r"""
#include "prompt_checks.hpp"
#include <cassert>
struct Guard {
    int stops=0,sensors=0,temperature=52000;
    bool stop=false,missing=false;
    void check(){
        ++stops;
        if(stop)throw 1;
    }
    int throttle(){
        ++sensors;
        if(missing)throw 2;
        return temperature;
    }
};
int main(){
    using flash::PromptChecks;
    using namespace std::chrono_literals;
    auto start=PromptChecks::Clock::time_point{}+1s;
    PromptChecks a,b;
    Guard g;
    a.layer(g,0,start);
    a.layer(g,1,start);
    a.layer(g,2,start+200ms);
    assert(g.stops==3 && g.sensors==2);
    b.layer(g,0,start+200ms);
    a.layer(g,3,start+999ms);
    assert(g.sensors==3);
    g.temperature=65000;
    a.layer(g,4,start+1s);
    a.layer(g,5,start+1001ms);
    assert(g.sensors==5);
    g.temperature=64999;
    a.layer(g,6,start+1010ms);
    a.layer(g,7,start+1020ms);
    a.layer(g,14,start+1021ms);
    assert(g.stops==10 && g.sensors==7);
    g.stop=true;
    try{a.layer(g,15,start+1022ms);assert(false);}catch(int k){assert(k==1);}
    g.stop=false;g.missing=true;
    try{a.layer(g,16,start+3s);assert(false);}catch(int k){assert(k==2);}
    assert(g.stops==12 && g.sensors==8);
}
"""
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "probe"
            subprocess.run([
                os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                "-I", str(root / "src"), "-x", "c++", "-", "-o", str(binary)
            ], input=source, text=True, check=True)
            subprocess.run([str(binary)], check=True)
