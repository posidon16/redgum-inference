#include "queue.hpp"
using namespace flash;
extern "C" hipError_t __real_hipLaunchKernel(const void*,dim3,dim3,void**,size_t,hipStream_t);
extern "C" hipError_t __wrap_hipLaunchKernel(const void* entry,dim3 grid,dim3 block,void** args,size_t extra,hipStream_t stream){
    if(!recording)return __real_hipLaunchKernel(entry,grid,block,args,extra,stream);
    try{recording->record(entry,grid,block,args,extra,stream);}
    catch(const std::exception& e){fprintf(stderr,"FAIL packet capture %s\n",e.what());_exit(78);}
    return hipSuccess;
}
