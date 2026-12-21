// Exercise grouped attention with ordinary and packed positions.
// Compare scores, untouched padding and scratch with a one-key wave.
#include "verify_device.hip"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using ds::State;
using ds::U;
static void check(hipError_t error){
    if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
}

template<class P> __global__ void one_key(State* row,P first,int ratio){
    int t=blockIdx.z,h=blockIdx.y,k=blockIdx.x,lane=threadIdx.x;
    if(k>=verify::length(verify::position(first,t)+1,ratio))return;
    row+=t;
    float value=0;
    for(int i=lane;i<512;i+=32){
        auto key=ds::tiles(row)[k/8*512+i];
        value+=ds::widen(row->qb[512*h+i])*ds::widen(key[k%8]);
    }
    value=ds::sum(value);
    if(!lane)row->logits[h*641+k]=value*0.04419417382415922f;
}

int main()try{
    std::mt19937 random(59199);
    std::vector<State> input(6),ref(6),got(6);
    auto value=[&](){
        float x=float(int(random()%65536)-32768)/8192.f;
        return U(std::bit_cast<unsigned>(x)>>16);
    };
    for(auto& state:input){
        for(U& u:state.qb)u=value();
        for(auto& row:state.attn_rows)for(U& u:row)u=value();
        for(float& z:state.logits)z=-1234.567f;
    }
    State* a=nullptr;
    constexpr size_t bytes=6*sizeof(State);
    check(hipMalloc(&a,bytes));
    int count=0;
    auto compare=[&](int n,auto p,int ratio,int keys){
        for(int test=0;test<2;test++){
            check(hipMemcpy(a,input.data(),bytes,hipMemcpyHostToDevice));
            if(test)verify::score_group<4,4,4><<<dim3((keys+31)/32,8,n),128>>>(a,p,ratio);
            else one_key<<<dim3(keys,32,n),32>>>(a,p,ratio);
            check(hipGetLastError());
            check(hipMemcpy((test?got:ref).data(),a,bytes,hipMemcpyDeviceToHost));
        }
        if(std::memcmp(ref.data(),got.data(),bytes))throw std::runtime_error("grouped scores differ");
        count++;
    };
    for(int ratio:{0,1,2})for(int n=1;n<=6;n++){
        auto length=[&](int end){return std::min(128,end)+(ratio?std::min(512,end/ratio):0);};
        for(int p:{0,6,29,122,258,382,1024,262138})compare(n,p,ratio,length(p+n));
        verify::Positions positions{};
        int maxkeys=0;
        for(int t=0;t<n;t++){
            positions.at[t]=t%2?123+t:262143-t;
            maxkeys=std::max(maxkeys,length(positions.at[t]+1));
        }
        compare(n,positions,ratio,maxkeys);
    }
    check(hipFree(a));
    std::printf("PASS %d grouped attention cases with one to six positions\n",count);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
