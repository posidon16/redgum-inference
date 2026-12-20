// Optional full-head test, run on each rank with its matching row band.
// Measures projection kernels only. All 64,640 scores must be bit identical.
#include "trunk.h"
#include "bf16_head.hpp"
#include "native_dense.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
namespace verify {
void parallel_linear(ds::State*,int,const ds::Quant*,unsigned,unsigned,ds::Stream,int,bool);
}
namespace {
void ok(hipError_t rc){
    if(rc!=hipSuccess)throw std::runtime_error(hipGetErrorString(rc));
}
struct Memory {
    std::vector<void*> ptrs;
    ~Memory(){for(auto p:ptrs)(void)hipFree(p);}
    template<class T>T* copy(const T* values,size_t count){
        void* p=nullptr;
        ok(hipMalloc(&p,sizeof(T)*count));
        ptrs.push_back(p);
        ok(hipMemcpy(p,values,sizeof(T)*count,hipMemcpyHostToDevice));
        return static_cast<T*>(p);
    }
};
}
int main(int argc,char** argv)try{
    if(argc!=3)return 2;
    int rank=std::stoi(argv[2]);
    if(rank!=0 && rank!=1)return 2;
    size_t free=0,total=0;
    ok(hipMemGetInfo(&free,&total));
    if(free<2ull<<30)throw std::runtime_error("need 2 GiB GPU memory");
    constexpr size_t n=64640,k=5120,size=2*n*k;
    flash::NativeDense file;
    file.open_path(argv[1]);
    std::vector<uint8_t> data,scales;
    if(!file.load("output.weight",2*n,k,data,scales))throw std::runtime_error("missing head");
    auto input=std::span<const uint8_t>(data).subspan(rank*size,size);
    flash::PackedHead head;
    if(!head.encode(input))throw std::runtime_error("head exception count");
    head.verify(input);
    Memory gpu;
    using namespace ds;
    Quant q[2]={{k,n,bf16_matrix,gpu.copy(input.data(),size),nullptr,nullptr,nullptr,nullptr},
                {k,n,bf16_head,gpu.copy(head.data.data(),head.data.size()),nullptr,nullptr,
                 gpu.copy(head.exceptions.data(),head.exceptions.size()),nullptr}};
    std::mt19937 gen(1214+rank);
    std::vector<State> original(6),actual(6);
    for(auto& t:original)for(auto& x:t.x)x=0x3e00|(gen()&0x80ff);
    auto a=gpu.copy(original.data(),original.size());
    hipEvent_t start,end;
    ok(hipEventCreate(&start));ok(hipEventCreate(&end));
    for(int width=1;width<=6;width++){
        auto run=[&](int mode){
            verify::parallel_linear(a,width,&q[mode],offsetof(State,x),0,nullptr,1,true);
        };
        for(int mode=0;mode<=1;mode++){
            for(int j=0;j<width;j++)ok(hipMemset(a[j].logits,mode?0xff:0,n*sizeof(float)));
            run(mode);
            ok(hipGetLastError());
            auto& target=mode?actual:original;
            ok(hipMemcpy(target.data(),a,width*sizeof(State),hipMemcpyDeviceToHost));
        }
        for(int j=0;j<width;j++)
            if(std::memcmp(original[j].logits,actual[j].logits,n*sizeof(float)))
                throw std::runtime_error("score mismatch");
        std::array<float,9> times[2];
        for(int i=0;i<9;i++)for(int j=0;j<2;j++){
            int mode=(i+j)&1;
            run(mode);
            ok(hipEventRecord(start));
            for(int rep=0;rep<8;rep++)run(mode);
            ok(hipEventRecord(end));ok(hipEventSynchronize(end));
            float elapsed;
            ok(hipEventElapsedTime(&elapsed,start,end));
            times[mode][i]=125*elapsed;
        }
        for(auto& samples:times)std::sort(samples.begin(),samples.end());
        printf("rank=%d width=%d original_us=%.2f packed_us=%.2f exact_scores=%zu\n",
               rank,width,times[0][4],times[1][4],width*n);
    }
    ok(hipEventDestroy(start));ok(hipEventDestroy(end));
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
