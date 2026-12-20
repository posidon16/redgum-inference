// Check the compiled six-token Q5 kernel against a scalar decoder. No model needed.
#include "trunk.h"
#include <array>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace verify {
void parallel_linear(ds::State*,int,const ds::Quant*,unsigned,unsigned,ds::Stream,int,bool);
}

namespace {
using ds::U;
using ds::B;
using ds::State;
constexpr int batch=6;
void check(hipError_t rc) {
    if(rc!=hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

struct Buffers {
    std::vector<void*> allocations;
    template<typename T> T* copy(const std::vector<T>& v) {
        void* p=nullptr;
        check(hipMalloc(&p,v.size()*sizeof(T)));
        allocations.push_back(p);
        check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
        return static_cast<T*>(p);
    }
    ~Buffers() {for(auto p:allocations) (void)hipFree(p);}
};

// Extract each field one bit at a time, independent of the HIP packing logic.
int field(const std::vector<B>& bytes,int index,int bits) {
    int value=0;
    for(int i=0;i<bits;++i){
        int p=index*bits+i;
        value|=((bytes[p/8]>>(p%8))&1)<<i;
    }
    return value;
}
U bf16(float x){
    unsigned u=std::bit_cast<unsigned>(x);
    return (u+0x7fff+((u>>16)&1))>>16;
}
int exercise(int k,int rows,int groups,bool logits,std::mt19937& rng) {
    Buffers gpu;
    std::vector<State> initial(batch);
    for(auto& row:initial){
        for(U& u:row.qb) u=bf16((int(rng()%16385)-8192)/4096.0f);
        for(U& u:row.oa) u=0xdead;
        for(float& f:row.logits) f=-12345.0f;
    }
    auto expected=initial;
    auto state=gpu.copy(initial);
    ds::Quant matrices[4]{};
    for(int g=0;g<groups;++g){
        const int blocks=k*rows/256;
        std::vector<B> codes(blocks*160),scale(blocks*6),bias(blocks*6);
        std::vector<U> d(blocks),dm(blocks);
        for(auto p:{&codes,&scale,&bias})for(auto& x:*p) x=rng()&255;
        for(auto& x:d) x=0x1400+rng()%2048;
        for(auto& x:dm) x=0x2800+rng()%2048;
        matrices[g]={k,rows,5,gpu.copy(codes),gpu.copy(scale),gpu.copy(bias),gpu.copy(d),gpu.copy(dm),false};
        for(int r=0;r<rows;++r){
            float sums[batch][32]{};
            for(int j=0;j<k;++j){
                int i=r*k+j, b=i/256;
                float sc=float(std::bit_cast<_Float16>(d[b]))*field(scale,i/32,6);
                float offset=float(std::bit_cast<_Float16>(dm[b]))*field(bias,i/32,6);
                float weight=sc*field(codes,i,5)-offset;
                int lane=(j%1024)/256*8+(j%256)/128*4+(j%32)/8;
                for(int t=0;t<batch;++t){
                    float x=std::bit_cast<float>(unsigned(initial[t].qb[g*k+j])<<16);
                    sums[t][lane]+=weight*x;
                }
            }
            for(int t=0;t<batch;++t){
                for(int half=16;half;half/=2)
                    for(int i=0;i<half;++i)sums[t][i]+=sums[t][i+half];
                if(logits)expected[t].logits[r]=sums[t][0];
                else expected[t].oa[g*rows+r]=bf16(sums[t][0]);
            }
        }
    }
    verify::parallel_linear(state,batch,matrices,offsetof(State,qb),offsetof(State,oa),nullptr,groups,logits);
    check(hipGetLastError());
    check(hipMemcpy(initial.data(),state,batch*sizeof(State),hipMemcpyDeviceToHost));
    for(int t=0;t<batch;++t){
        if(std::memcmp(&expected[t],&initial[t],sizeof(State))){
            std::fprintf(stderr,"mismatch width=%d rows=%d groups=%d logits=%d token=%d\n",k,rows,groups,int(logits),t);
            throw std::runtime_error("GPU state differs from scalar reference");
        }
    }
    return batch*rows*groups;
}
}

int main(){
    try {
        size_t free=0,total=0;
        check(hipMemGetInfo(&free,&total));
        if(free<192ULL*1024*1024)throw std::runtime_error("insufficient free VRAM for test");
        std::mt19937 rng(1214);
        int count=0;
        for(int k:{256,1024,1280,4096,5120}){
            count+=exercise(k,127,1,false,rng);
            count+=exercise(k,128,1,true,rng);
            if(k<=4096)count+=exercise(k,63,4,false,rng);
        }
        std::printf("PASS %d Q5 outputs, including FP32 logits, BF16 groups and state guards\n",count);
    } catch(const std::exception& e){
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
