// Optional checkpoint test. Compare every packed draft coefficient and
// every BF16 projection output with the original wave kernel on one rank.
// Timings intentionally repeat a single matrix and may hit the GPU cache.
#include "spark_device.hip"
#include "draft.hpp"
#include "spark_pack.hpp"
#include <random>
#include <cmath>
#include <algorithm>
#include <bit>
#include <cstdio>
void check(hipError_t code){
    if(code!=hipSuccess)throw std::runtime_error(hipGetErrorString(code));
}
using namespace spark_gpu;
struct Trial{
    std::mt19937 rnd;
    size_t checked=0,scores=0;
    float total[2]={};
    template<int K,int Batch=5>
    void test(const char* label,std::vector<U> host,int groups=1){
        int rows=int(host.size()/K)/groups;
        std::vector<uint8_t> pack=flash::spark::pack_projection(host,K);
        for(unsigned i=0;i<host.size();i++){
            unsigned v=pack[i],m=v&127,e=m>>3;
            int scale=pack[host.size()+(i/K/32)*(K/32)+(i%K/32)]-127;
            float exact=std::ldexp(float((e?8:0)+(m&7)),scale+int(e?e:1)-10);
            if(std::bit_cast<unsigned>((v&128)?-exact:exact)>>16!=host[i])throw std::runtime_error("FP8 roundtrip");
        }
        checked+=host.size();
        std::vector<U> input((Batch==6?128:5)*K*groups);
        for(auto& x:input)x=(rnd()&0x81ff)|0x3e00;
        U *w[2],*x,*y;
        check(hipMalloc(&w[0],host.size()*2));
        check(hipMalloc(&w[1],pack.size()));
        check(hipMalloc(&x,input.size()*2));
        check(hipMalloc(&y,groups*rows*Batch*2));
        check(hipMemcpy(w[0],host.data(),host.size()*2,hipMemcpyHostToDevice));
        check(hipMemcpy(w[1],pack.data(),pack.size(),hipMemcpyHostToDevice));
        check(hipMemcpy(x,input.data(),input.size()*2,hipMemcpyHostToDevice));
        hipEvent_t begin,end;
        check(hipEventCreate(&begin));check(hipEventCreate(&end));
        for(int n=(Batch==6?1:5);n<=Batch;n++){
            auto run=[&](int mode){
                projection(mode?5:1);
                product_rows<K,Batch>(w[mode],x,y,rows,nullptr,groups,K*groups,rows*groups,n,K==15360?126:-1);
            };
            std::vector<U> ref(n*groups*rows),actual(ref);
            for(int mode=0;mode<2;mode++){
                check(hipMemset(y,mode?255:0,ref.size()*2));
                run(mode);
                check(hipGetLastError());
                check(hipMemcpy((mode?actual:ref).data(),y,ref.size()*2,hipMemcpyDeviceToHost));
            }
            if(actual!=ref)throw std::runtime_error(std::string("score mismatch ")+label);
            scores+=ref.size();
            if constexpr(K==15360){
                // Emulate both ranks on this device. The split must cover
                // entire scale groups, and remain exact across ring wrap.
                std::vector<float> weight(H);
                for(auto& v:weight)v=float(int(rnd()&65535)-32768)/32768.f;
                float* norm;
                check(hipMalloc(&norm,H*sizeof(float)));
                check(hipMemcpy(norm,weight.data(),H*sizeof(float),hipMemcpyHostToDevice));
                ds::rms<H><<<n,256>>>(y,norm);
                check(hipMemcpy(ref.data(),y,ref.size()*2,hipMemcpyDeviceToHost));
                U* halves;
                check(hipMalloc(&halves,ref.size()*2));
                for(int rank=0;rank<2;rank++){
                    Device d{};
                    auto span=std::span<const U>(host).subspan(rank*host.size()/2,host.size()/2);
                    auto shard=flash::spark::pack_projection(span,K);
                    check(hipMemcpy(w[1],shard.data(),shard.size(),hipMemcpyHostToDevice));
                    d.main=w[1];d.partial=halves+rank*ref.size()/2;
                    project_seed(d,x,126,n,nullptr);
                }
                join_seed<<<n,256>>>(halves,halves+ref.size()/2,y,norm);
                check(hipMemcpy(actual.data(),y,ref.size()*2,hipMemcpyDeviceToHost));
                if(ref!=actual)throw std::runtime_error("split seed mismatch");
                check(hipFree(halves));check(hipFree(norm));
                check(hipMemcpy(w[1],pack.data(),pack.size(),hipMemcpyHostToDevice));
                scores+=ref.size();
            }
            if(n!=(Batch==6?3:5))continue;
            std::array<float,9> times[2];
            for(int rep=0;rep<9;rep++)for(int j=0;j<2;j++){
                int mode=(rep+j)&1;
                run(mode);
                check(hipEventRecord(begin));
                for(int z=0;z<8;z++)run(mode);
                check(hipEventRecord(end));check(hipEventSynchronize(end));
                float ms=0;
                check(hipEventElapsedTime(&ms,begin,end));
                times[mode][rep]=ms*125;
            }
            for(int j=0;j<2;j++){std::sort(times[j].begin(),times[j].end());total[j]+=times[j][4];}
            printf("%s K%d n%d %.2f -> %.2f us\n",label,K,n,times[0][4],times[1][4]);fflush(stdout);
        }
        check(hipFree(w[0]));check(hipFree(w[1]));check(hipFree(x));check(hipFree(y));
        check(hipEventDestroy(begin));check(hipEventDestroy(end));
    }
};
// Trial keys must leave every discarded slot, old history and query row untouched.
// Exercise both sides of the 128-row wrap and the end of the 256K range.
static void check_key_commit(){
    constexpr int layers=3,span=128,cols=512,entry=span*cols;
    constexpr int stride=(span+5)*cols;
    std::mt19937 rnd(19211);
    std::vector<U> live(layers*stride),scratch(layers*entry),gold,got(live.size());
    for(auto& v:live)v=U(rnd());
    for(auto& v:scratch)v=U(rnd());
    Device d{};
    U *keys=nullptr,*next=nullptr;
    check(hipMalloc(&keys,live.size()*sizeof(U)));
    check(hipMalloc(&next,scratch.size()*sizeof(U)));
    check(hipMemcpy(next,scratch.data(),scratch.size()*sizeof(U),hipMemcpyHostToDevice));
    for(int l=0;l<layers;l++)d.l[l].cache=keys+l*stride;
    size_t tested=0;
    for(int n=1;n<=6;n++){
        for(int start:{0,1,125,126,127,128,257,262144-n}){
            gold=live;
            check(hipMemcpy(keys,live.data(),live.size()*sizeof(U),hipMemcpyHostToDevice));
            for(int l=0;l<layers;l++)for(int j=0;j<n;j++){
                int row=(start+j)%span;
                std::copy_n(scratch.data()+l*entry+cols*row,cols,gold.data()+l*stride+cols*row);
            }
            publish_next(d,next,start,n,nullptr);
            check(hipGetLastError());
            check(hipMemcpy(got.data(),keys,live.size()*sizeof(U),hipMemcpyDeviceToHost));
            if(got!=gold)throw std::runtime_error("incorrect committed draft keys");
            tested+=got.size();
        }
    }
    check(hipFree(keys));check(hipFree(next));
    printf("Checked %zu BF16 components across draft ring commits\n",tested);
}
int main(int argc,char** argv)try{
    if(argc!=3)return 2;
    int rank=std::stoi(argv[2]);
    if(rank!=0 && rank!=1)return 2;
    std::vector<U> malformed(1024,0x3f81);
    bool rejected=false;
    try{(void)flash::spark::pack_projection(malformed,32);}
    catch(const std::runtime_error&){rejected=true;}
    if(!rejected)throw std::runtime_error("inexact coefficient accepted");
    check_key_commit();
    flash::Model model(argv[1],flash::Model::Role::DSpark);
    flash::spark::Layout d(model);
    Trial t;
    t.test<15360,6>("fc",d.read<U>("dspark.fc.weight",5120,15360));
    for(int i=40;i<43;i++){
        std::string p="blk."+std::to_string(i)+".";
        auto m=[&](std::string key,int n,int k,int split=0){
            auto a=d.read<U>(p+key+".weight",n,k);
            if(!split)return a;
            int rows=split==1?1:split==2?n:2;
            int width=n*k/rows/2;
            std::vector<U> b(a.size()/2);
            for(int r=0;r<rows;r++)std::copy_n(a.data()+(2*r+rank)*width,width,b.data()+r*width);
            return b;
        };
        t.test<5120>("qa",m("attn_q_a",1280,5120));
        t.test<1280>("qb",m("attn_q_b",32768,1280,1));
        t.test<5120>("kv",m("attn_kv",512,5120));
        t.test<5120,6>("kv seed",m("attn_kv",512,5120));
        std::vector<U> oa;
        for(int j=0;j<4;j++){
            auto a=m("attn_output_a.g"+std::to_string(4*rank+j),1024,4096);
            oa.insert(oa.end(),a.begin(),a.end());
        }
        t.test<4096>("oa",oa,4);
        t.test<4096>("ob",m("attn_output_b",5120,8192,2));
        t.test<5120>("gu",m("ffn_gate_up_shexp",4608,5120,3));
        t.test<1152>("down",m("ffn_down_shexp",5120,2304,2));
    }
    printf("Exact weights (including KV reuse) %zu outputs %zu total %.2f -> %.2f us\n",t.checked,t.scores,t.total[0],t.total[1]);
    return 0;
}catch(const std::exception& err){fprintf(stderr,"%s\n",err.what());return 1;}
