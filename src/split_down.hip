#include "verify_device.hip"
// CPU computes the first host_rows outputs of each half. Each card
// completes the remaining rows of its own FP4 projection with the
// same product and reduction as an entirely resident expert.
namespace ds {
__global__ void projected_tail(State* a,const B* staged,const U* x,int host_rows){
    int r=blockIdx.x*8+threadIdx.x/32;
    int e=blockIdx.y;
    auto tile=staged+(e*(D-host_rows)+r)*mx::Active::down;
    int lane=threadIdx.x&31;
    U y=rounded(product<F,0>(tile,x+e*F,lane));
    if(!lane)a->all[e][host_rows+r]=y;
}
__global__ void gather_split(State* a,int mapping,const U* host,int rows){
    int k=blockIdx.x*256+threadIdx.x;
    gather_body(a,mapping,k<rows?host:a->all[0]);
}
void tail_project(State* a,Stream s,const B* weights,const U* x,int rows,int count){
    projected_tail<<<dim3((D-rows)/8,count),256,0,s>>>(a,weights,x,rows);
}
void tail_combine(State* a,Stream s,int mask,const U* cold,int rows){
    gather_split<<<20,256,0,s>>>(a,mask,cold,rows);
}
}
