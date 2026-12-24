// Compare full and compact index scoring on an idle gfx1201. Run with
// build/bin/native_index [device]. No model files are needed.
#include "trunk.hip"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

using namespace ds;
constexpr int queries=64;

static void check(hipError_t code){
    if(code!=hipSuccess)throw std::runtime_error(hipGetErrorString(code));
}
template<class T> T* allocate(size_t count){
    T* data=nullptr;
    check(hipMalloc(&data,sizeof(T)*count));
    return data;
}

__global__ void initialize(U* data,int count){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<count){
        unsigned v=i*275604541u+65537u;
        v^=v>>13;v*=0x7feb352d;
        data[i]=narrow((int(v%1048576)-524288)*.000002f);
    }
}

// Exercise the cutoff and tie order with signed zero, infinities, random
// float bits and large tied groups. Both paths start with the same scores.
__global__ void initialize_scores(Prompt full,Prompt packed,int mode){
    int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    if(i>=full.start+t+1)return;
    unsigned v=i*2741772031u+871330619u*t;
    float x=(v>>6)*.000001f;
    if(mode==1)x=(i&1)?-0.f:0.f;
    if(mode==2)x=(i%3)?INFINITY:-INFINITY;
    if(mode==3)x=__uint_as_float(v);
    if(mode==4)x=float(i%11);
    full.idx[t].scores[i]=packed.idx[t].scores[i]=x;
}

__global__ void compare_scores(Prompt full,Prompt packed,int* errors,int edge){
    int t=blockIdx.x,n=full.start+1+t,id=threadIdx.x;
    auto* blocks=packed.keep+flash256::mask_words*t;
    auto* bits=full.keep+flash256::mask_words*t;
    int rows=surviving_rows(blocks,n);
    for(int k=id;k<2048;k+=256){
        int b=blocks[k];
        if(b<0 || b>=(n+7)/8 || (k && b<=blocks[k-1]) || !(bits[b/8]&(1<<(b&7))))
            atomicAdd(errors,1);
    }
    for(int i=id;i<rows;i+=256){
        int j=unpack_position(blocks,i);
        float& a=full.idx[t].scores[j];
        float& b=packed.idx[t].blocks[i];
        if(__float_as_uint(a)!=__float_as_uint(b))atomicAdd(errors+1,1);
        // Force nonfinite cutoffs and ties after verifying the real scores.
        if(edge==1)a=b=-INFINITY;
        if(edge==2)a=b=__uint_as_float(0xffc01234u);
        if(edge==3)a=b=i%4?-0.f:0.f;
    }
}

__global__ void compare_selected(Prompt full,Prompt packed,int* errors){
    int i=blockIdx.x*256+threadIdx.x;
    if(full.selected[i]!=packed.selected[i])atomicAdd(errors+2,1);
}

int main(int argc,char** argv)try{
    check(hipSetDevice(argc>1?std::stoi(argv[1]):0));
    Prompt full{},packed{};
    auto data=[](int n){
        auto* p=allocate<U>(n);
        initialize<<<(n+255)/256,256>>>(p,n);
        return p;
    };
    U* keys=data(flash256::capacity*128);
    full.temp=packed.temp=data(queries*4096);
    full.scratch=packed.scratch=data(queries*32);
    for(Prompt* p:{&full,&packed}){
        p->n=queries;
        p->idx=allocate<Index>(queries);
        p->keep=allocate<int>(queries*flash256::mask_words);
        p->selected=allocate<int>(queries*512);
    }
    auto* errors=allocate<int>(3);
    check(hipMemset(errors,0,3*sizeof(int)));
    int tested=0;
    for(int start:{16384,16411,20483,32761,65536,131068,196600,262080}){
        full.start=packed.start=start;
        int end=start+queries;
        const dim3 grid((end+127)/128,queries);
        for(int mode:{0,1,2,3,4}){
            initialize_scores<<<dim3((end+255)/256,queries),256>>>(full,packed,mode);
            filter_batch<false><<<queries,256>>>(full,0);
            filter_batch<true><<<queries,256>>>(packed,0);
            for(int edge:{0,1,2,3}){
                score_matrix<<<grid,128>>>(full,keys,0,1,24);
                score_matrix<false,true><<<dim3(128,queries),128>>>(packed,keys,0,1,24);
                compare_scores<<<queries,256>>>(full,packed,errors,edge);
                select_batch<<<queries,256>>>(full,0,1);
                select_survivors<<<queries,256>>>(packed,0);
                compare_selected<<<queries*2,256>>>(full,packed,errors);
                check(hipGetLastError());
                tested+=queries;
            }
        }
    }
    check(hipDeviceSynchronize());
    int bad[3]{};
    check(hipMemcpy(bad,errors,sizeof(bad),hipMemcpyDeviceToHost));
    printf("%d rows, block errors %d, score errors %d, position errors %d\n",tested,bad[0],bad[1],bad[2]);
    for(auto* p:{&full,&packed}){
        check(hipFree(p->idx));check(hipFree(p->keep));check(hipFree(p->selected));
    }
    check(hipFree(keys));check(hipFree(full.temp));check(hipFree(full.scratch));check(hipFree(errors));
    return bad[0] || bad[1] || bad[2];
}catch(const std::exception& error){
    fprintf(stderr,"%s\n",error.what());
    return 1;
}
