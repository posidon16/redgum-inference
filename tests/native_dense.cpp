// Exercise actual gfx1201 paths for original dense weights. No model inputs.
#include "trunk.h"
#include "verify_device.hpp"
#include "mx_layout.h"
#include "expert.hpp"
#include "prefill.h"
#include "batch.h"
#include "bf16_head.hpp"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace ds {
void projected_gate(const B*,const U*,U*,U*,int,Stream);
void runpanel(const U*,const U*,U*,U*,U*,int,int,int,int,int,int,Stream);
}
namespace verify {
void gram_half(ds::State*,int,ds::Quant,int,ds::Stream);
void link_trial(ds::State*,int,int,const ds::Layer&,int,ds::Stream);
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
// Use checkpoint indices, independent of the layout used by pack().
template<int K> void check_expert_layout(std::mt19937& rng){
    static_assert(K==5120 || K==1152);
    constexpr int n=K==5120?2304:5120;
    constexpr int stride=K==5120?mx::Active::gate:mx::Active::down;
    std::vector<B> codes(K/2),scale(K/32),packed(n*stride);
    std::vector<U> reference(n*K),actual(n*K),inputs(64*K);
    for(auto& x:inputs)x=bf(float(int(rng()%16385)-8192)/4096);
    flash::Input<K> x;
    x.set(inputs.data());
    constexpr float magnitudes[]={0,.5f,1,1.5f,2,3,4,6};
    for(int row=0;row<n;row++){
        for(auto& c:codes)c=B(rng());
        for(int j=0;j<K/32;j++){
            bool tail=K==1152 && j>=32;
            scale[j]=tail?B(104+rng()%36):B(112+rng()%16);
        }
        auto w=packed.data()+row*stride;
        flash::pack<K>({codes.data(),scale.data()},w);
        float lane[32]{};
        for(int k=0;k<K;k++){
            int q=(codes[k/2]>>(4*(k%2)))&15;
            float v=std::ldexp(magnitudes[q&7],int(scale[k/32])-127);
            if(q&8)v=-v;
            reference[row*K+k]=bf(v);
            int j=(k/32)%32;
            lane[j]=std::fma(v,fp(inputs[k]),lane[j]);
        }
        for(int d=16;d;d/=2)for(int i=0;i<d;i++)lane[i]+=lane[i+d];
        if(std::bit_cast<unsigned>(lane[0])!=std::bit_cast<unsigned>(flash::dot(w,x)))
            throw std::runtime_error("MXFP4 CPU product vs checkpoint");
    }
    Buffers gpu;
    auto w=gpu.copy(packed);
    auto out=gpu.copy(actual);
    ds::expand_mx(w,out,n,K,nullptr);
    check(hipMemcpy(actual.data(),out,actual.size()*sizeof(U),hipMemcpyDeviceToHost));
    if(reference!=actual)throw std::runtime_error("MXFP4 GPU unpack vs checkpoint");
    if constexpr(K==5120){
        auto y=gpu.copy(std::vector<U>(64*n));
        auto in=gpu.copy(inputs);
        ds::projected_gate(w,in,out,y,64,nullptr);
        check(hipMemcpy(actual.data(),out,actual.size()*sizeof(U),hipMemcpyDeviceToHost));
        for(int row=0;row<n;row++)for(int k=0;k<K;k++){
            int block=(row/16)*(2*K)+(k/128)*256+((k/8)%16)*16+row%16;
            if(actual[8*block+k%8]!=reference[row*K+k])
                throw std::runtime_error("MXFP4 prefill panel vs checkpoint");
        }
    }
}
// Compare grouped dispatch with the original independent expert kernels.
// Sparse locations catch writes into rows outside the submitted batch.
void repeated_experts(std::mt19937& rng){
    Buffers gpu;
    using M=mx::Active;
    std::vector<B> weights(6*M::unit);
    for(auto& v:weights)v=B(rng());
    // The last four blocks of each down row use unpacked scale bytes.
    for(int e=0;e<6;e++)for(int i=0;i<5120;i++){
        auto p=weights.data()+e*M::unit+2*M::matrix+i*M::down+M::tile;
        for(int j=0;j<4;j++)p[j]=B(112+rng()%16);
    }
    auto bank=gpu.copy(weights);
    auto staged=gpu.copy(std::vector<B>(weights.size()));
    hipStream_t tx{};
    hipEvent_t input{},output{};
    check(hipStreamCreateWithFlags(&tx,hipStreamNonBlocking));
    check(hipEventCreateWithFlags(&input,hipEventDisableTiming));
    check(hipEventCreateWithFlags(&output,hipEventDisableTiming));
    std::vector<float> lut(65536);
    for(int i=0;i<65536;i++){
        auto g=std::fmin(10.f,fp(U(i)));
        lut[i]=g/(1.f+std::exp(-g));
    }
    auto table=gpu.copy(lut);
    std::vector<State> initial(batch),ref(batch),test(batch);
    for(auto& a:initial)for(auto& x:a.work.x)x=bf(float(int(rng()%1025)-512)/2048.f);
    auto state=gpu.copy(initial);
    for(int n:{1,2,3,4,6})for(int sparse:{0,1}){
        verify::Group group{};
        group.state=state;
        for(int t=0;t<n;t++)for(int k=0;k<6;k++){
            if(sparse && (t+2*k)%5>=2)continue;
            group.loc[group.count]=t*6+k;
            group.weights[group.count++]=bank+((t+k)%6)*M::unit;
        }
        auto bytes=initial.size()*sizeof(State);
        check(hipMemcpy(state,initial.data(),bytes,hipMemcpyHostToDevice));
        verify::issue(group,table,nullptr);
        check(hipMemcpy(ref.data(),state,bytes,hipMemcpyDeviceToHost));
        // Compare the staged suffix against the original full product.
        // The same expert can be staged once for several different inputs.
        if(n==4 && !sparse){
            for(int jobs:{2,3})for(int first:{0,jobs==2?1536:1024})for(bool shared:{false,true}){
                verify::Partial p{};
                p.first=first;
                p.rows=jobs;
                std::vector<U> acts(jobs*1152);
                auto expected=initial;
                auto span=size_t(5120-first)*M::down;
                for(int t=0;t<jobs;t++){
                    int k=shared?(6-t)%6:t,e=(t+k)%6;
                    p.location[t]=6*t+k;
                    p.slot[t]=shared?0:t;
                    std::memcpy(acts.data()+t*1152,ref[t].all[k],1152*sizeof(U));
                    std::memcpy(expected[t].all[k]+first,ref[t].gpu[k]+first,(5120-first)*sizeof(U));
                    if(!shared || !t){
                        const auto* w=bank+e*M::unit+2*M::matrix+first*M::down;
                        check(hipMemcpy(staged+p.slot[t]*span,w,span,hipMemcpyDeviceToDevice));
                    }
                }
                auto input=gpu.copy(acts);
                check(hipMemcpy(state,initial.data(),bytes,hipMemcpyHostToDevice));
                verify::finish_partial(state,p,staged,input,nullptr);
                check(hipMemcpy(test.data(),state,bytes,hipMemcpyDeviceToHost));
                if(std::memcmp(expected.data(),test.data(),bytes))
                    throw std::runtime_error("staged partial down mismatch");
            }
        }
        for(int limit:{2,3}){
            check(hipMemcpy(state,initial.data(),bytes,hipMemcpyHostToDevice));
            verify::repeated(group,table,limit,nullptr);
            check(hipMemcpy(test.data(),state,bytes,hipMemcpyDeviceToHost));
            if(std::memcmp(ref.data(),test.data(),bytes))
                throw std::runtime_error("repeated expert dispatch mismatch");

            check(hipMemcpy(state,initial.data(),bytes,hipMemcpyHostToDevice));
            check(hipMemsetAsync(staged,0,weights.size(),tx));
            for(int e=0;e<6;e++){
                verify::Group part{};part.state=state;
                auto offset=e*M::unit;
                for(int i=0;i<group.count;i++)if(group.weights[i]==bank+offset){
                    part.loc[part.count]=group.loc[i];
                    part.weights[part.count++]=staged+offset;
                }
                if(!part.count)continue;
                auto copy=[&](int begin,int end){
                    check(hipMemcpyAsync(staged+offset+begin,bank+offset+begin,end-begin,
                                         hipMemcpyDeviceToDevice,tx));
                };
                copy(0,2*M::matrix);
                check(hipEventRecord(input,tx));
                copy(2*M::matrix,M::unit);
                check(hipEventRecord(output,tx));
                check(hipStreamWaitEvent(nullptr,input,0));
                verify::repeated(part,table,limit,nullptr,output);
            }
            check(hipMemcpy(test.data(),state,bytes,hipMemcpyDeviceToHost));
            if(std::memcmp(ref.data(),test.data(),bytes))
                throw std::runtime_error("phased expert dispatch mismatch");
        }
    }
    check(hipStreamDestroy(tx));
    check(hipEventDestroy(input));
    check(hipEventDestroy(output));
    puts("PASS grouped MXFP4 experts, sparse, repeated and phased assignments");
}
void run(int width,int format,std::mt19937& rng){
    Buffers gpu;
    bool head=format==ds::bf16_matrix || format==ds::bf16_head;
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
                if(format==ds::bf16_head){
                    if(v==0)v=bf(0.25f);
                    if(i%width<32)v=(i&1)?0x8000:bf(2.f);
                }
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
        if(format==ds::bf16_head){
            flash::PackedHead packed;
            if(!packed.encode(weights))throw std::runtime_error("unexpected head overflow");
            packed.verify(weights);
            matrix={width,rows,format,gpu.copy(packed.data),nullptr,nullptr,gpu.copy(packed.exceptions),nullptr};
            if(packed.encode(std::vector<B>(width*2)))throw std::runtime_error("head overflow fallback");
        }else matrix={width,rows,format,gpu.copy(weights),head?nullptr:gpu.copy(scales),nullptr,nullptr,nullptr};
        if(!head){
            int stride=width+(width==4096?64:0);
            std::vector<U> data(rows*stride),x(width*16),out(rows*16);
            U *work=gpu.copy(data);
            ds::prompt_dense(matrix,gpu.copy(x),gpu.copy(out),work,16,nullptr);
            check(hipMemcpy(data.data(),work,data.size()*2,hipMemcpyDeviceToHost));
            for(int i=0;i<rows;i++)if(memcmp(data.data()+i*stride,expected.data()+i*width,width*2))
                throw std::runtime_error("MXFP8 prefill expansion");
            if(group==0){
                // Exercise both packed and flat paths on a partial last
                // row tile. Input aliases the start of the scratch arena.
                constexpr int n=2049;
                Buffers large;
                std::vector<U> inputs(n*width),ref(n*rows),got(n*rows);
                for(auto& t:inputs)t=bf(float(int(rng()%8193)-4096)/4096);
                auto scratch=large.copy(std::vector<U>(n*30720));
                check(hipMemcpy(scratch,inputs.data(),inputs.size()*2,hipMemcpyHostToDevice));
                auto dest=large.copy(ref);
                ds::runpanel(scratch,work,dest,scratch+6144*n,scratch+13312*n,
                             n,rows,width,width,rows,stride,nullptr);
                check(hipMemcpy(ref.data(),dest,ref.size()*2,hipMemcpyDeviceToHost));
                check(hipMemset(dest,255,ref.size()*2));
                check(hipMemset(scratch+13312*n,255,rows*stride*2));
                ds::prompt_dense(matrix,scratch,dest,work,n,nullptr,scratch);
                check(hipMemcpy(got.data(),dest,got.size()*2,hipMemcpyDeviceToHost));
                if(ref!=got)throw std::runtime_error("MXFP8 direct WMMA panels");
            }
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

void grouped(std::mt19937& rng){
    Buffers gpu;
    ds::Layer layer{};
    auto matrix=[&](int rows,int width){
        std::vector<B> data(size_t(rows)*width),scales(data.size()/1024);
        for(auto& x:data)x=B((rng()%127)|((rng()&1)<<7));
        for(auto& x:scales)x=B(111+rng()%12);
        return ds::Quant{width,rows,ds::mx8,gpu.copy(data),gpu.copy(scales),nullptr,nullptr,nullptr};
    };
    layer.qa=matrix(1280,5120);
    layer.kv=matrix(512,5120);
    layer.gu=matrix(2560,5120);
    layer.ngram=matrix(25600,6144);
    layer.shared_width=1280;
    layer.attn.fn=layer.ffn.fn=gpu.copy(std::vector<float>(24*20480,0.5f));
    std::vector<State> host(4),expected(4),actual(4);
    for(auto& t:host){
        auto fill=[&](auto& v){for(auto& x:v)x=bf(float(int(rng()%8193)-4096)/4096);};
        fill(t.ngram);fill(t.x);fill(t.work.x);
        for(auto& stream:t.h)fill(stream);
    }
    auto a=gpu.copy(host);
    auto b=gpu.copy(host);
    for(int n:{2,3,4}){
        for(int part=0;part<2;part++){
            verify::link_trial(a,n,part,layer,0,nullptr);
            verify::link_trial(b,n,part,layer,4,nullptr);
        }
        for(int i=0;i<n;i++)ds::linear(layer.ngram,a[i].ngram,a[i].kvtable,nullptr);
        for(int rank=0;rank<2;rank++)verify::gram_half(b,n,layer.ngram,rank,nullptr);
        check(hipGetLastError());
        const size_t size=sizeof(State)*host.size();
        check(hipMemcpy(expected.data(),a,size,hipMemcpyDeviceToHost));
        check(hipMemcpy(actual.data(),b,size,hipMemcpyDeviceToHost));
        if(memcmp(expected.data(),actual.data(),size))
            throw std::runtime_error("native fused links or split Engram projection");
    }
    puts("PASS MXFP8 links, gates and both halves of the 25600 x 6144 Engram projection");
}
}
int main()try{
    size_t free=0,total=0;
    check(hipMemGetInfo(&free,&total));
    if(free<256ull*1024*1024)throw std::runtime_error("insufficient free VRAM");
    std::mt19937 rng(1214);
    for(int k:{1024,1280,4096,5120,6144})run(k,ds::mx8,rng);
    run(5120,ds::bf16_matrix,rng);
    run(5120,ds::bf16_head,rng);
    verify::specialize(true);
    for(int k:{1280,4096})run(k,ds::mx8,rng);
    grouped(rng);
    repeated_experts(rng);
    check_expert_layout<5120>(rng);
    check_expert_layout<1152>(rng);
    puts("PASS MXFP4 packing, host products and both GPU expansion layouts");
    puts("PASS native MXFP8 prefill, grouped outputs, BF16 head and 1–6 row decode");
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
