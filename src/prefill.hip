#include <hip/hip_runtime.h>
#include "prefill.h"

#include "mx_layout.h"

namespace ds {

using I8=short __attribute__((ext_vector_type(8)));
using F8=float __attribute__((ext_vector_type(8)));
using W=unsigned int;
__device__ inline U bf16_bits(float v){
    W x=__float_as_uint(v);
    return (x+32767+((x>>16)&1))>>16;
}
template<int M,int N,int G=0,bool scatter=false>
__global__ void gemm(const U* __restrict__ a,const U* __restrict__ b,U* __restrict__ c,int rows,int cols,int k,int xs,int ys,int bs,const int* mapping=nullptr){
    int lane=threadIdx.x&31,half=lane/16,id=lane%16;
    int bx=blockIdx.x,by=blockIdx.y;
    if constexpr(G>0){
        int linear=by*gridDim.x+bx;
        int start=(by/G)*G;
        int within=linear-start*gridDim.x;
        int height=min(G,int(gridDim.y)-start);
        bx=within/height;by=start+within%height;
    }
    int row=by*(16*M);
    int col=(bx*4+threadIdx.x/32)*(16*N);
    if(col>=cols)return;
    F8 acc[M][N]{};
    #pragma unroll 2
    for(int t=0;t<k;t+=16){
        I8 x[M],y[N];
        #pragma unroll
        for(int m=0;m<M;m++){
            int i=row+16*m+id;
            x[m]=i<rows?*reinterpret_cast<const I8*>(a+i*xs+t+8*half):I8{};
        }
        #pragma unroll
        for(int n=0;n<N;n++){
            int j=col+16*n+id;
            y[n]=j<cols?*reinterpret_cast<const I8*>(b+j*bs+t+8*half):I8{};
        }
        #pragma unroll
        for(int m=0;m<M;m++){
            #pragma unroll
            for(int n=0;n<N;n++)
                acc[m][n]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x[m],y[n],acc[m][n]);
        }
    }
    #pragma unroll
    for(int m=0;m<M;m++){
        #pragma unroll
        for(int n=0;n<N;n++){
            int j=col+n*16+id;
            #pragma unroll
            for(int i=0;i<8;i++){
                int r=row+16*m+8*half+i;
                if(r<rows && j<cols)c[(scatter?mapping[r]:r)*ys+j]=bf16_bits(acc[m][n][i]);
            }
        }
    }
}
template<int M,int N,int G=0> void product(const U* x,const U* w,U* y,int n,int rows,int k,int xs,int ys,Stream s,int bs){
    gemm<M,N,G><<<dim3((rows+64*N-1)/(64*N),(n+16*M-1)/(16*M)),128,0,s>>>(x,w,y,n,rows,k,xs,ys,bs);
}
void matrix_product(const U* x,const U* w,U* y,int n,int rows,int k,int tile,Stream s,int xs,int ys,int bs){
    if(!bs)bs=k;
    if(!xs)xs=k;if(!ys)ys=rows;
    // Traverse a panel of eight output tiles before leaving the weight tile.
    if(n>=512)return product<4,4,8>(x,w,y,n,rows,k,xs,ys,s,bs);
    if(tile==0)product<1,2>(x,w,y,n,rows,k,xs,ys,s,bs);
    if(tile==1)product<2,2>(x,w,y,n,rows,k,xs,ys,s,bs);
    if(tile==2)product<2,4>(x,w,y,n,rows,k,xs,ys,s,bs);
    if(tile==3)product<4,4>(x,w,y,n,rows,k,xs,ys,s,bs);
}
// One lane expands eight K values. Each four-lane group covers one
// 32-value native MXFP4 block using its original exponent byte.
template<int K> __device__ inline void expand_vector(const B* packed,U* out,int item){
    int r=item/(K/8),k=item%(K/8),block=k/4,lane=block%32,g=k%4;
    const B* tile=packed+r*(K==5120?mx::Active::gate:mx::Active::down)+(block/32)*mx::Active::tile;
    int n=min(32,K/32-(block/32)*32);
    bool compact=mx::packed && n==32;
    W e=compact?112+((tile[lane&15]>>(lane>=16?4:0))&15):tile[lane];
    float mult=__uint_as_float(e>=2?(e-1)<<23:0x200000u<<e);
    const B* src=tile+(compact?16:n)+n*(4*g)+(lane/4)*16+(lane%4);
    I8 value{};
    #pragma unroll
    for(int i=0;i<4;i++){
        W pair=src[i*4];
        #pragma unroll
        for(int t=0;t<2;t++){
            W nib=(pair>>(4*t))&15;
            W byte=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,nib&7)&255;
            U h=U((byte<<8)|((nib&8)<<12));
            value[i+4*t]=bf16_bits(float(__builtin_bit_cast(_Float16,h))*mult);
        }
    }
    reinterpret_cast<I8*>(out)[item]=value;
}
// The two BF16 matrices fit together in the existing expansion area.
// Independent workgroups decode either matrix or gather the input rows.
constexpr int gate_items=2304*5120,down_items=1152*5120;
static_assert(gate_items+down_items<=32*1024*1024);
__global__ void mixed_expand(const B* w,U* out,const U* x,const int* items,U* rows){
    constexpr int gates=gate_items/2048,down=down_items/2048;
    int j=blockIdx.x;
    if(j<gates)expand_vector<5120>(w,out,j*256+threadIdx.x);
    else if(j<gates+down)expand_vector<1152>(w+2*mx::Active::matrix,out+gate_items,(j-gates)*256+threadIdx.x);
    else{
        int at=(j-gates-down)*256+threadIdx.x;
        rows[at]=x[items[at/5120]/6*5120+at%5120];
    }
}
void gather_expert(const B* w,U* weights,const U* x,const int* items,U* rows,int count,Stream s){
    int blocks=(gate_items+down_items)/2048+count*20;
    mixed_expand<<<blocks,256,0,s>>>(w,weights,x,items,rows);
}
void scatter_expert(const U* x,const U* w,U* out,const int* items,int count,Stream s){
    auto launch=[&]<int M,int N>(){
        const dim3 grid(5120/(64*N),(count+16*M-1)/(16*M));
        gemm<M,N,0,true><<<grid,128,0,s>>>(x,w,out,count,5120,1152,1152,5120,1152,items);
    };
    if(count<=32)launch.template operator()<1,2>();
    else if(count<128)launch.template operator()<2,2>();
    else launch.template operator()<4,4>();
}
template<int K> __global__ void unpack(const B* packed,U* out,int rows){
    int item=blockIdx.x*256+threadIdx.x;
    if(item<rows*K/8)expand_vector<K>(packed,out,item);
}
void expand_mx(const B* p,U* out,int rows,int width,Stream s){
    int blocks=(rows*width/8+255)/256;
    if(width==5120)unpack<5120><<<blocks,256,0,s>>>(p,out,rows);
    if(width==1152)unpack<1152><<<blocks,256,0,s>>>(p,out,rows);
}
}


#include "panels.inc"
