#pragma once
#include "attention_speed.hpp"
#include <chrono>

namespace flash {
// Measure the headroom for recording a single layer at a time. The
// position is held fixed within a test. No cached result is replayed.
struct GraphProbe {
    using Clock=std::chrono::steady_clock;
    Card& c;
    ds::State* a;
    int pos;
    hipGraphExec_t att[layers]{},route[layers]{};
    ds::Post* mapped;
    struct Result {
        u16 projection[hidden];
        ds::Post post;
    };
    void attention(int l){
        ds::pre_attention(a,c.layer[l],pos,c.stream,3479,13);
    }
    void router(int l){
        // A local second summand isolates dispatch from the other card.
        // Avoid aliasing writes. a->a is only read by the residual here.
        ds::select_experts(a,c.layer[l],a->a,c.stream,mapped,13);
    }
    template<class F>void capture(hipGraphExec_t& executable,F fn){
        hipGraph_t graph{};
        HIP_OK(hipStreamBeginCapture(c.stream,hipStreamCaptureModeThreadLocal));
        fn();
        HIP_OK(hipStreamEndCapture(c.stream,&graph));
        auto result=hipGraphInstantiate(&executable,graph,nullptr,nullptr,0);
        HIP_OK(hipGraphDestroy(graph));
        HIP_OK(result);
    }
    GraphProbe(Card& card,int position):c(card),a(c.a),pos(position){
        c.select();
        void* output=nullptr;
        HIP_OK(hipHostGetDevicePointer(&output,c.work,0));
        mapped=static_cast<ds::Post*>(output);
        auto started=Clock::now();
        for(int l=0;l<layers;l++){
            capture(att[l],[&]{attention(l);});
            capture(route[l],[&]{router(l);});
        }
        printf("capture rank=%d pos=%d ms=%.3f\n",c.card,pos,std::chrono::duration<double,std::milli>(Clock::now()-started).count());
    }
    ~GraphProbe(){
        (void)hipSetDevice(c.card);
        for(auto& list:{att,route})for(int l=0;l<layers;l++)if(list[l])(void)hipGraphExecDestroy(list[l]);
    }
    void pass(int flags,Result* out=nullptr){
        for(int l=0;l<layers;l++){
            if(flags&1)HIP_OK(hipGraphLaunch(att[l],c.stream));
            else attention(l);
            if(out)c.get(out[l].projection,a->a,hidden);
            if(flags&4)c.sync();
            if(flags&2)HIP_OK(hipGraphLaunch(route[l],c.stream));
            else router(l);
            if((flags&8) || out)c.sync();
            if(out)out[l].post=*c.work;
        }
    }
    void check(){
        std::vector<Result> ref(layers),candidate(layers);
        long checked=0;
        for(int flags:{12,13,14,15,0,1,2,3}){
            AttentionTest init(c);
            pass(flags,candidate.data());
            for(int l=0;l<layers;l++){
                const auto& value=candidate[l];
                Runner::check(value.post.route);
                for(auto x:value.projection)require(std::isfinite(expand(x)),"graph projection nonfinite");
                for(auto x:value.post.x)require(std::isfinite(expand(x)),"graph activation nonfinite");
                if(flags==12)ref[l]=value;
                else{
                    require(!memcmp(ref[l].projection,value.projection,2*hidden),"graph projection");
                    require(!memcmp(&ref[l].post,&value.post,sizeof(ds::Post)),"graph route");
                    checked+=2*hidden+2*chosen;
                }
            }
        }
        printf("graphcheck rank=%d pos=%d values=%ld PASS\n",c.card,pos,checked);
    }
    void bench(){
        std::vector<int> modes{12,13,14,15,8,9,10,11,0,3};
        for(int round=0;round<2;round++){
            if(round)std::reverse(modes.begin(),modes.end());
            for(int flags:modes){
                // Reset the input at each pass using an existing device
                // copy. Preserve nonzero activations and bounded values.
                auto iteration=[&]{
                    HIP_OK(hipMemcpyAsync(a->x,a->ngram,hidden*2,hipMemcpyDeviceToDevice,c.stream));
                    ds::begin(a,c.stream);
                    pass(flags);
                };
                iteration();c.sync();
                constexpr int iterations=12;
                auto t=Clock::now();
                auto cpu=std::clock();
                for(int i=0;i<iterations;i++)iteration();
                c.sync();
                double dt=std::chrono::duration<double>(Clock::now()-t).count();
                printf("graphbench rank=%d pos=%d flags=%d round=%d ms=%.4f cpu=%.3f\n",
                    c.card,pos,flags,round,1e3*dt/iterations,(std::clock()-cpu)/double(CLOCKS_PER_SEC)/dt);
                Runner::check(c.work->route);
            }
        }
    }
};
inline void graph_probe(Runner& run){
    run.helper=std::make_unique<Partner>();
    for(int pos:{63,511,1023,31743}){
        run.both([&](int r){
            GraphProbe test(*run.c[r],pos);
            test.check();
        });
        run.both([&](int r){
            GraphProbe test(*run.c[r],pos);
            test.bench();
        });
    }
    printf("graph PASS\n");
}
}
