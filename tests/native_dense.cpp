// Exercise actual gfx1201 paths for original dense weights. No model inputs.
#include "trunk.h"
#include "batch.h"
#include <bit>
#include <cmath>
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
constexpr int batch=6,rows=64;
void check(hipError_t e){
    if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
struct Buffers {
    std::vector<void*> memory;
    template<class T> T* copy(const std::vector<T>& values){
        void* p=nullptr;
        size_t n=values.size()*sizeof(T);
        check(hipMalloc(&p,n));
        memory.push_back(p);
        check(hipMemcpy(p,values.data(),n,hipMemcpyHostToDevice));
        return static_cast<T*>(p);
    }
    ~Buffers(){for(void* p:memory)(void)hipFree(p);}
};
U bf(float x){
    unsigned v=std::bit_cast<unsigned>(x);
    return (v+32767+((v>>16)&1))>>16;
}
float fp(U v){return std::bit_cast<float>(unsigned(v)<<16);}
void run(int width,int format,std::mt19937& rng){
    Buffers gpu;
    bool head=format==ds::bf16_matrix;
    int groupCount=width==4096?4:1;
    std::vector<State> state(batch);
    for(auto& a:state)for(auto& x:a.qb)x=bf(float(int(rng()%8193)-4096)/4096);
    State* device=gpu.copy(state);
    auto reference=state;
    ds::Quant matrices[4]{};
    for(int group=0;group<groupCount;group++){
        std::vector<B> weights(rows*width*(head?2:1)),scales(rows*width/1024);
        for(auto& b:scales)b=B(111+rng()%14);
        std::vector<U> expected(rows*width);
        for(int i=0;i<rows*width;i++){
            if(head){
                U v=bf(float(int(rng()%257)-128)/256);
                memcpy(weights.data()+2*i,&v,2);
                expected[i]=v;
            }else{
                int code=(i%127)|((rng()&1)<<7),m=code&7,e=(code>>3)&15;
                weights[i]=code;
                int exponent=int(scales[(i/width/32)*(width/32)+(i%width)/32])-127;
                double normal=e?(1.0+m/8.0)*std::pow(2.0,e-7):double(m)/512;
                expected[i]=bf(float((code&128?-1:1)*normal*std::pow(2.0,exponent)));
            }
        }
        auto& matrix=matrices[group];
        matrix={width,rows,format,gpu.copy(weights),head?nullptr:gpu.copy(scales),nullptr,nullptr,nullptr};
        if(!head){
            int stride=width+(width==4096?64:0);
            std::vector<U> data(rows*stride),x(width*16),out(rows*16);
            U *work=gpu.copy(data);
            ds::prompt_dense(matrix,gpu.copy(x),gpu.copy(out),work,16,nullptr);
            check(hipMemcpy(data.data(),work,data.size()*2,hipMemcpyDeviceToHost));
            for(int i=0;i<rows;i++)if(memcmp(data.data()+i*stride,expected.data()+i*width,width*2))
                throw std::runtime_error("MXFP8 prefill expansion");
        }
        for(int r=0;r<rows;r++){
            float acc[batch][32]{};
            for(int j=0;j<width;j++){
                float v=fp(expected[r*width+j]);
                for(int t=0;t<batch;t++)
                    acc[t][(j/8)%32]+=v*fp(state[t].qb[group*width+j]);
            }
            for(int t=0;t<batch;t++){
                for(int h=16;h;h/=2)for(int i=0;i<h;i++)acc[t][i]+=acc[t][i+h];
                if(head)reference[t].logits[r]=acc[t][0];
                else reference[t].oa[group*rows+r]=bf(acc[t][0]);
            }
        }
        std::vector<float> y(rows);
        float* d=gpu.copy(y);
        ds::linear_f32(matrix,device->qb+group*width,d,nullptr);
        check(hipMemcpy(y.data(),d,rows*4,hipMemcpyDeviceToHost));
        for(int i=0;i<rows;i++){
            if(head?y[i]!=reference[0].logits[i]:bf(y[i])!=reference[0].oa[group*rows+i])
                throw std::runtime_error("native single row");
        }
    }
    for(int n=1;n<=batch;n++){
        verify::parallel_linear(device,n,matrices,offsetof(State,qb),offsetof(State,oa),nullptr,groupCount,head);
        check(hipGetLastError());
        check(hipMemcpy(state.data(),device,batch*sizeof(State),hipMemcpyDeviceToHost));
        for(int i=0;i<n;i++)if(memcmp(&state[i],&reference[i],sizeof(State)))
            throw std::runtime_error("native multi-row comparison");
    }
}
}
int main()try{
    size_t free=0,total=0;
    check(hipMemGetInfo(&free,&total));
    if(free<256ull*1024*1024)throw std::runtime_error("insufficient free VRAM");
    std::mt19937 rng(1214);
    for(int k:{1024,1280,4096,5120,6144})run(k,ds::mx8,rng);
    run(5120,ds::bf16_matrix,rng);
    puts("PASS native MXFP8 prefill, grouped outputs, BF16 head and 1–6 row decode");
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
