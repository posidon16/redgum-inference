// Check five-row DSpark inputs and routing against separate link, balance and
// scoring launches. Compare all state bytes, including scratch and padding.
#include "spark_device.hip"
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using ds::State;
using ds::U;
constexpr int rows=spark_gpu::N;
static_assert(rows==5);

void check(hipError_t err){
    if(err!=hipSuccess)throw std::runtime_error(hipGetErrorString(err));
}

struct Memory {
    std::vector<void*> blocks;
    ~Memory(){for(auto p:blocks)(void)hipFree(p);}
    template<class T> T* take(size_t n){
        void* p=nullptr;
        check(hipMalloc(&p,n*sizeof(T)));
        blocks.push_back(p);
        return static_cast<T*>(p);
    }
};

__global__ void score(State* a,const float* router){
    a+=blockIdx.y;
    int e=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float z=0;
    for(int i=lane;i<5120;i+=32)
        z=fmaf(router[5120*e+i],ds::widen(a->work.x[i]),z);
    z=ds::sum(z);
    if(!lane)a->score[e]=z;
}

// Select without a parallel sort. Ties go to the lowest unused index.
__global__ void select_three(State* a,const float* bias){
    a+=blockIdx.x;
    int i=threadIdx.x;
    __shared__ float weights[128],scores[128];
    float z=a->score[i];
    weights[i]=sqrtf(z>20.f?z:log1pf(expf(z)));
    scores[i]=weights[i]+bias[i];
    __syncthreads();
    if(i)return;
    auto& route=a->work.route;
    float den=0;
    for(int j=0;j<3;j++){
        int best=-1;
        for(int k=0;k<128;k++){
            bool used=false;
            for(int t=0;t<j;t++)if(route.id[t]==k)used=true;
            if(!used && (best<0 || scores[k]>scores[best]))best=k;
        }
        route.id[j]=best;
        den+=weights[best];
    }
    for(int j=0;j<3;j++)
        route.weights[j]=weights[route.id[j]]*(1.5f/(den+1e-20f));
}

void check_inputs(Memory& mem,State* a){
    spark_gpu::projection(5);
    std::mt19937 rng(24618);
    auto weights=[&](int n){
        std::vector<float> v(n);
        for(auto& x:v)x=(int(rng()%2049)-1024)/8192.f;
        auto p=mem.take<float>(n);
        check(hipMemcpy(p,v.data(),n*sizeof(float),hipMemcpyHostToDevice));
        return p;
    };
    auto matrix=[&](int n){
        size_t count=n*5120;
        std::vector<uint8_t> bytes(count+count/1024);
        for(size_t i=0;i<bytes.size();i++){
            unsigned x=rng();
            bytes[i]=i<count?(x&128u)|(x%127u):107+x%13;
        }
        auto p=mem.take<uint8_t>(bytes.size());
        check(hipMemcpy(p,bytes.data(),bytes.size(),hipMemcpyHostToDevice));
        return reinterpret_cast<U*>(p);
    };
    spark_gpu::Stage layer{};
    layer.attn={weights(24*20480),weights(3),weights(24),nullptr};
    layer.qa=matrix(1280);
    layer.kv=matrix(512);
    std::vector<State> input(rows),expected(rows),got(rows);
    size_t bytes=rows*sizeof(State);
    for(int test=0;test<12;test++){
        auto bf=[&](){return U((rng()%2)*32768+(118+rng()%11)*128+rng()%128);};
        for(auto& s:input){
            for(auto& h:s.h)for(auto& v:h)v=test?bf():0;
            for(auto& v:s.x)v=test?bf():0;
        }
        check(hipMemcpy(a,input.data(),bytes,hipMemcpyHostToDevice));
        spark_gpu::mix_rows<<<dim3(50,rows),128>>>(a,layer.attn);
        spark_gpu::product_rows<5120>(layer.qa,a->x,a->qr,1280,nullptr);
        spark_gpu::product_rows<5120>(layer.kv,a->x,a->key,512,nullptr);
        check(hipGetLastError());
        check(hipMemcpy(expected.data(),a,bytes,hipMemcpyDeviceToHost));
        check(hipMemcpy(a,input.data(),bytes,hipMemcpyHostToDevice));
        spark_gpu::draft_inputs(a,layer,nullptr);
        check(hipGetLastError());
        check(hipMemcpy(got.data(),a,bytes,hipMemcpyDeviceToHost));
        if(std::memcmp(expected.data(),got.data(),bytes))
            throw std::runtime_error("DSpark input mismatch");
    }
    std::printf("PASS DSpark links and 107520 native QA and KV outputs\n");
}

void check_router(Memory& mem,State* a){
    std::mt19937 rng(17033);
    auto weights=[&](int n,float scale){
        std::vector<float> v(n);
        for(auto& x:v)x=(int(rng()%2049)-1024)*scale/1024;
        auto p=mem.take<float>(n);
        check(hipMemcpy(p,v.data(),n*sizeof(float),hipMemcpyHostToDevice));
        return p;
    };
    std::vector<State> input(rows),expected(rows),got(rows);
    auto bf=[&](){return U((rng()%2)*32768+(118+rng()%11)*128+rng()%128);};
    size_t bytes=rows*sizeof(State);
    for(int test=0;test<12;test++){
        spark_gpu::Stage layer{};
        auto& link=layer.ffn;
        link={weights(24*20480,.125f),weights(3,.125f),weights(24,1.f),nullptr};
        layer.router=weights(128*5120,test<2?0.f:(test==2?1.f:.10f));
        layer.bias=weights(128,test<3?0.f:.02f);
        for(auto& s:input){
            for(auto& h:s.h)for(auto& v:h)v=test?bf():0;
            for(auto& v:s.work.x)v=test?bf():0;
        }
        check(hipMemcpy(a,input.data(),bytes,hipMemcpyHostToDevice));
        spark_gpu::mix_rows<<<dim3(50,rows),128>>>(a,link);
        ds::balance<true><<<dim3(1,rows),32>>>(a,link);
        score<<<dim3(32,rows),128>>>(a,layer.router);
        select_three<<<rows,128>>>(a,layer.bias);
        check(hipGetLastError());
        check(hipMemcpy(expected.data(),a,bytes,hipMemcpyDeviceToHost));
        check(hipMemcpy(a,input.data(),bytes,hipMemcpyHostToDevice));
        spark_gpu::route_draft(a,layer,nullptr);
        check(hipGetLastError());
        check(hipMemcpy(got.data(),a,bytes,hipMemcpyDeviceToHost));
        if(std::memcmp(expected.data(),got.data(),bytes))
            throw std::runtime_error("DSpark link or route mismatch");
    }
    std::printf("PASS DSpark links, 7680 scores and 60 top-three selections including ties\n");
}
}

int main()try{
    Memory mem;
    auto a=mem.take<State>(rows);
    check_inputs(mem,a);
    check_router(mem,a);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
