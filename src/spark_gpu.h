#pragma once
#include "trunk.h"

namespace spark_gpu {
using ds::U;
using ds::B;
using ds::Stream;
using ds::State;
// The host can read the first pass of this particular top-two reduction.
inline constexpr int peak_walk=5, peak_blocks=256;
struct Stage {
    ds::Link attn,ffn;
    const U *qa,*qb,*kv,*oa,*ob,*gu,*down;
    const float *qr_norm,*kv_norm,*sink,*router,*bias;
    const B *weights;
    U *cache;
};
struct Device {
    State* a;
    Stage l[3];
    const U *main,*prev,*next;
    const float *norm,*outnorm,*table;
    U *context,*keys,*query,*partial;
    float *scores;
    int *path;
    float* margin;
};
void projection(int mode);
bool packed_projection();
void project_seed(Device,const U*,int,int,Stream);
void finish_seed(Device,const U*,const U*,int,int,Stream);
void attention(Device,int,int,Stream);
void start_group(State*,Stream);
void experts(Device,int,const State*,Stream,bool grouped=false);
void walk(Device,const State*,int,Stream);
void test_walk(Device,const State*,int,Stream,int,float);
}
