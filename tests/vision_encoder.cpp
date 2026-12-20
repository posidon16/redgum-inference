// Numerical harness for the standalone vision encoder. Run on an idle GPU.
#include "../vision/encoder.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace redgum::vision;
static void check(hipError_t rc) {
    if(rc!=hipSuccess)throw std::runtime_error(hipGetErrorString(rc));
}
int main(int argc,char** argv)try{
    if(argc!=8){
        std::cerr<<"Usage: vision_encoder WEIGHTS GRID_H GRID_W PATCHES OUTPUT GPU RUNS\n";
        return 2;
    }
    int h=std::stoi(argv[2]),w=std::stoi(argv[3]),card=std::stoi(argv[6]),runs=std::stoi(argv[7]);
    if(h<=0 || w<=0 || h>3072 || w>3072 || span(h,w)>1024 || runs<=0)return 2;
    int fd=open(argv[1],O_RDONLY|O_CLOEXEC);
    struct stat st{};
    if(fd<0 || fstat(fd,&st) || size_t(st.st_size)!=header_bytes+weight_bytes)return 3;
    auto file=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if(file==MAP_FAILED)return 3;
    auto data=static_cast<const uint8_t*>(file);
    std::vector<B> input(h*w*588),output(((h+2)/3)*((w+2)/3)*5120);
    if(!std::ifstream(argv[4],std::ios::binary).read(reinterpret_cast<char*>(input.data()),input.size()*2))
        throw std::runtime_error("incomplete patches");
    check(hipSetDevice(card));
    size_t available,total;
    check(hipMemGetInfo(&available,&total));
    if(available<workspace_bytes+(130<<20))throw std::runtime_error("insufficient GPU memory");
    void* scratch;
    check(hipMalloc(&scratch,workspace_bytes));
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    for(int i=0;i<runs;i++){
        auto start=std::chrono::steady_clock::now();
        encode(data+header_bytes,scratch,input.data(),h,w,output.data(),stream);
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cout<<ms<<std::endl;
    }
    if(!std::ofstream(argv[5],std::ios::binary).write(reinterpret_cast<char*>(output.data()),output.size()*2))
        throw std::runtime_error("output failed");
    check(hipStreamDestroy(stream));
    check(hipFree(scratch));
    munmap(file,st.st_size);
    return 0;
}catch(const std::exception& ex){
    std::cerr<<ex.what()<<"\n";
    return 1;
}
