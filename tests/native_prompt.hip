// Check native prefill expansion and scatter against the separate kernels.
// Usage: build/bin/native_prompt [device]. No model files are needed.
#include "trunk.hip"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ds;

static void check(hipError_t code){
    if(code!=hipSuccess)throw std::runtime_error(hipGetErrorString(code));
}
template<class T> T* room(size_t n){
    T* p=nullptr;
    check(hipMalloc(&p,n*sizeof(T)));
    return p;
}
template<class T> T* upload(const std::vector<T>& data){
    auto* p=room<T>(data.size());
    check(hipMemcpy(p,data.data(),data.size()*sizeof(T),hipMemcpyHostToDevice));
    return p;
}

static void separate(Prompt p,const B* w,int offset,int count,const float* lut){
    auto* ids=p.items+offset;
    route_inputs<<<dim3(20,count),256>>>(p.x,ids,p.query);
    if(count>256)projected_gate(w,p.query,p.weights,p.temp,count,nullptr);
    else{
        expand_mx(w,p.weights,2304,5120,nullptr);
        matrix_product(p.query,p.weights,p.temp,count,2304,5120,count<=64?0:1,nullptr);
    }
    activate_batch<<<dim3(5,count),256>>>(p.temp,p.low,1152,lut);
    expand_mx(w+2*mx::Active::matrix,p.weights,5120,1152,nullptr);
    matrix_product(p.low,p.weights,p.query,count,5120,1152,count<=32?0:count<128?1:3,nullptr);
    route_outputs<<<dim3(20,count),256>>>(p.query,ids,p.scratch);
}

// Compare all Engram columns on both sides of the panel threshold. Use
// an odd final slab and protect both packed operands and the result.
template<class T>
__global__ void pattern(T* dst,int size,int kind){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size)return;
    unsigned h=i*2533329971u+341;
    h^=h>>13;h*=0x7feb352d;
    if(kind==0)dst[i]=narrow((int(h%10007)-5003)*.0002f);
    if(kind==1)dst[i]=h%127+128*((h>>10)&1);
    if(kind==2)dst[i]=118+h%10;
}

static void engram(){
    constexpr int k=6144,cols=25600,max_n=2051,packed=32<<20,guard=1024;
    B* bytes=room<B>(k*cols);
    B* scales=room<B>(k*cols/1024);
    pattern<<<k*cols/256,256>>>(bytes,k*cols,1);
    pattern<<<k*cols/1024/256,256>>>(scales,k*cols/1024,2);
    Quant w{k,cols,mx8,bytes,scales,nullptr,nullptr,nullptr};
    Prompt p{};
    p.x=room<U>(k*max_n);
    p.scratch=room<U>(cols*max_n+guard);
    p.query=room<U>(16384*max_n+guard);
    p.weights=room<U>(packed+guard);
    pattern<<<k*max_n/256,256>>>(p.x,k*max_n,0);
    std::vector<U> reference(cols*max_n),chunk(1<<20);
    auto safe=[](U* end){
        std::vector<U> result(guard);
        check(hipMemcpy(result.data(),end,guard*sizeof(U),hipMemcpyDeviceToHost));
        if(result!=std::vector<U>(guard,0x5b5b))throw std::runtime_error("panel overrun");
    };
    for(int n:{2047,2048,2051}){
        p.n=n;
        prompt_dense(w,p.x,p.scratch,p.weights,n,nullptr);
        check(hipGetLastError());
        check(hipMemcpy(reference.data(),p.scratch,cols*n*sizeof(U),hipMemcpyDeviceToHost));
        check(hipMemset(p.scratch,91,(cols*n+guard)*sizeof(U)));
        check(hipMemset(p.query,91,(16384*n+guard)*sizeof(U)));
        check(hipMemset(p.weights,91,(packed+guard)*sizeof(U)));
        engram_panels(p,w,nullptr);
        check(hipGetLastError());
        safe(p.scratch+cols*n);safe(p.query+16384*n);safe(p.weights+packed);
        for(int i=0;i<cols*n;i+=int(chunk.size())){
            int count=std::min(int(chunk.size()),cols*n-i);
            check(hipMemcpy(chunk.data(),p.scratch+i,count*sizeof(U),hipMemcpyDeviceToHost));
            if(!std::equal(chunk.begin(),chunk.begin()+count,reference.begin()+i))
                throw std::runtime_error("Engram output mismatch at "+std::to_string(n)+" rows");
        }
    }
    for(auto* a:{p.x,p.scratch,p.query,p.weights})check(hipFree(a));
    check(hipFree(bytes));check(hipFree(scales));
    printf("Engram projection matched at 2047, 2048 and 2051 rows\n");
}

int main(int argc,char** argv)try{
    check(hipSetDevice(argc>1?std::stoi(argv[1]):0));
    std::mt19937 rng(137);
    std::vector<B> weight(mx::Active::unit);
    for(auto& b:weight)b=rng();
    // The last four down scales are stored unpacked.
    for(int i=0;i<5120;i++)for(int j=0;j<4;j++)
        weight[2*mx::Active::matrix+i*mx::Active::down+mx::Active::tile+j]=112+rng()%16;
    constexpr int rows=512,offset=37;
    std::vector<U> x(5120*rows);
    for(auto& a:x)a=U(0x3b00+(rng()%512)+(rng()%2)*32768);
    std::vector<int> ids(rows+offset,-1);
    for(int i=0;i<rows;i++)ids[i+offset]=6*((i*13)%rows)+(i%6);
    std::vector<float> table(65536);
    for(unsigned i=0;i<table.size();i++){
        float a=std::fmin(std::bit_cast<float>(i<<16),10.f);
        table[i]=a/(1.f+std::exp(-a));
    }
    auto* lut=upload(table);
    auto* w=upload(weight);
    Prompt p{};
    p.x=upload(x);p.items=upload(ids);p.weights=room<U>(32*1024*1024);
    p.query=room<U>(5120*rows);p.low=room<U>(1152*rows);p.temp=room<U>(2304*rows);
    constexpr size_t extent=6*5120*rows;
    p.scratch=room<U>(extent);
    std::vector<U> ref(extent),got(extent);
    int tests=0;
    for(int n:{1,13,32,33,40,64,65,91,127,128,151,175,192,221,255,256,257,511,512}){
        check(hipMemset(p.scratch,42,extent*sizeof(U)));
        separate(p,w,offset,n,lut);
        check(hipGetLastError());
        check(hipMemcpy(ref.data(),p.scratch,extent*sizeof(U),hipMemcpyDeviceToHost));
        check(hipMemset(p.scratch,42,extent*sizeof(U)));
        check(hipMemset(p.weights,91,(32<<20)*sizeof(U)));
        check(hipMemset(p.query,91,rows*5120*sizeof(U)));
        prompt_expert(p,w,offset,n,lut,nullptr);
        check(hipGetLastError());
        check(hipMemcpy(got.data(),p.scratch,extent*sizeof(U),hipMemcpyDeviceToHost));
        if(ref!=got)throw std::runtime_error("output or guard mismatch at "+std::to_string(n)+" rows");
        ++tests;
    }
    printf("%d expert sizes matched including all unselected slots\n",tests);
    for(auto* a:{p.x,p.weights,p.query,p.low,p.temp,p.scratch})check(hipFree(a));
    check(hipFree(w));check(hipFree(p.items));check(hipFree(lut));
    engram();
    return 0;
}catch(const std::exception& error){
    fprintf(stderr,"%s\n",error.what());
    return 1;
}
