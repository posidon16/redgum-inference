// Optional full-head test, run on each rank with its matching row band.
// Measures projection kernels only. All 64,640 scores must be bit identical.
#include "trunk.h"
#include "spark_gpu.h"
#include <numeric>
#include <cmath>
#include "bf16_head.hpp"
#include "native_dense.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
namespace verify {
void parallel_head(ds::State*,int,const float*,const ds::Quant&,ds::Stream);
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
// Compare the DSpark projection against a full uncompressed head on the
// same inputs. Also compare the indexed walk with a masked full walk.
void check_shortlist(Memory& gpu,int rank,ds::State* a,ds::Quant* q){
    using namespace spark_gpu;
    constexpr int batch=5,half=64640;
    std::mt19937 rng(419+rank);
    std::vector<int> ids(2*half);
    std::iota(ids.begin(),ids.end(),0);
    for(int r=0;r<2;r++){
        auto start=ids.begin()+r*half;
        std::shuffle(start,start+half,rng);
        std::sort(start,start+draft_rows);
    }
    std::copy(ids.begin()+half,ids.begin()+half+draft_rows,ids.begin()+draft_rows);
    std::vector<State> states(batch),ref(batch);
    std::vector<float> norm(5120,1);
    for(auto& st:states){
        st.pre[0]=1;
        for(auto& x:st.h[0])x=0x3e00|(rng()&0x80ff);
    }
    Device d{};
    d.a=a;d.outnorm=gpu.copy(norm.data(),norm.size());
    d.indices=gpu.copy(ids.data(),2*draft_rows);
    size_t size=batch*sizeof(State);
    ok(hipMemcpy(a,states.data(),size,hipMemcpyHostToDevice));
    verify::parallel_head(a,batch,d.outnorm,q[0],nullptr);
    ok(hipMemcpy(ref.data(),a,size,hipMemcpyDeviceToHost));
    ok(hipMemcpy(a,states.data(),size,hipMemcpyHostToDevice));
    indexed_head(d,q[1],rank,nullptr);
    ok(hipMemcpy(states.data(),a,size,hipMemcpyDeviceToHost));
    for(int t=0;t<batch;t++)for(int i=0;i<draft_rows;i++){
        int row=ids[rank*draft_rows+i]-rank*half;
        if(std::memcmp(&states[t].logits[i],&ref[t].logits[row],sizeof(float)))
            throw std::runtime_error("indexed draft projection mismatch");
    }

    std::vector<U> markov(2*half*256);
    std::vector<float> scores(2*half*batch);
    std::array<int,batch> path[2]{};
    std::array<float,batch> gap[2]{};
    d.path=gpu.copy(path[0].data(),batch);d.margin=gpu.copy(gap[0].data(),batch);
    d.scores=gpu.copy(scores.data(),scores.size());
    auto peer=gpu.copy(states.data(),batch);
    U* transitions=gpu.copy(markov.data(),markov.size());
    d.prev=d.next=transitions;
    for(int mode=0;mode<3;mode++){
        // Force ties, exercise the early exit, then follow the complete
        // five-step chain with a different Markov row at every position.
        if(mode==2)for(auto& v:markov)v=0x3d00|(rng()&0x80ff);
        if(mode==2)ok(hipMemcpy(transitions,markov.data(),markov.size()*sizeof(U),hipMemcpyHostToDevice));
        float threshold=mode==1?1.f:0.f;
        for(auto& v:scores)v=mode==2?float(rng()%10000)/1000:0;
        std::array<float,3*peak_blocks> scratch[batch]{};
        for(int indexed=0;indexed<2;indexed++){
            for(int r=0;r<2;r++){
                for(int t=0;t<batch;t++){
                    auto out=states[t].logits;
                    std::fill_n(out,half,-INFINITY);
                    for(int i=0;i<draft_rows;i++){
                        int row=ids[r*draft_rows+i]-r*half;
                        out[indexed?i:row]=scores[(t*2+r)*half+row];
                    }
                }
                ok(hipMemcpy(r?peer:a,states.data(),size,hipMemcpyHostToDevice));
            }
            if(indexed)indexed_walk(d,peer,95,nullptr,threshold);
            else test_walk(d,peer,95,nullptr,peak_walk,threshold);
            ok(hipMemcpy(path[indexed].data(),d.path,batch*sizeof(int),hipMemcpyDeviceToHost));
            ok(hipMemcpy(gap[indexed].data(),d.margin,batch*sizeof(float),hipMemcpyDeviceToHost));
            if(indexed && !mode)for(int t=0;t<batch;t++){
                ok(hipMemcpy(scratch[t].data(),a[t].raw,sizeof scratch[t],hipMemcpyDeviceToHost));
                for(int i=0;i<peak_blocks;i++){
                    if(scratch[t][i]!=0 || scratch[t][i+peak_blocks]!=0 ||
                       scratch[t][i+2*peak_blocks]!=ids[i*(draft_rows/peak_blocks)])
                        throw std::runtime_error("indexed draft peak groups differ");
                }
            }
        }
        if(path[0]!=path[1] || gap[0]!=gap[1] || (mode<2 && path[0][0]!=ids.front()))
            throw std::runtime_error("indexed draft walk mismatch");
    }
    printf("rank=%d indexed scores=%d tied, stopped and full walks exact\n",rank,batch*draft_rows);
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
    check_shortlist(gpu,rank,a,q);
    ok(hipEventDestroy(start));ok(hipEventDestroy(end));
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
