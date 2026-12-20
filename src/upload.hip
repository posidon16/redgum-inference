#include <hip/hip_runtime.h>
#include <cstdint>
namespace flash {
using V16=uint4;
static_assert(sizeof(V16)==16);
__global__ void mapped_transfer(V16* __restrict__ dst,const V16* __restrict__ src,int length){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int stride=blockDim.x*gridDim.x;
    for(;i<length;i+=4*stride){
        V16 x=src[i],y{},z{},w{};
        if(i+stride<length)y=src[i+stride];
        if(i+2*stride<length)z=src[i+2*stride];
        if(i+3*stride<length)w=src[i+3*stride];
        dst[i]=x;
        if(i+stride<length)dst[i+stride]=y;
        if(i+2*stride<length)dst[i+2*stride]=z;
        if(i+3*stride<length)dst[i+3*stride]=w;
    }
}
hipError_t mapped_upload(uint8_t* dst,const uint8_t* src,int len,hipStream_t s,int grid){
    if(!dst || !src || ((uintptr_t(dst)|uintptr_t(src)|len)&15) || grid<1 || grid>16 || len<=0)
        return hipErrorInvalidValue;
    mapped_transfer<<<grid,128,0,s>>>((V16*)dst,(const V16*)src,len/16);
    return hipGetLastError();
}
}
