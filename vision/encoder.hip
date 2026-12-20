#include "encoder.h"
#include <stdexcept>
#include <string>

namespace redgum::vision {
using Tile = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));
__device__ inline B round_bf(float x) {
    unsigned v = __float_as_uint(x);
    return (v + 32767 + ((v >> 16) & 1)) >> 16;
}
__device__ inline float fp(B x) { return __uint_as_float(unsigned(x)<<16); }
__device__ inline Tile load(const B* p) { return *reinterpret_cast<const Tile*>(p); }
__device__ inline Acc dot(Tile a, Tile b, Acc c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,b,c);
}

// Wave-local 64x64 output, FP32 accumulator. Include bias before BF16 rounding.
template<bool Bias, bool Residual, bool Patch=false>
__global__ void linear(const B* x, const B* weight, const B* bias, B* out, int n, int width, int k) {
    int lane=threadIdx.x%32, id=lane%16, half=lane/16;
    int row=blockIdx.y*64, col=blockIdx.x*256+(threadIdx.x/32)*64;
    if(col>=width)return;
    Acc sum[4][4]{};
    #pragma unroll 2
    for(int t=0;t<k;t+=16) {
        Tile a[4], b[4];
        #pragma unroll
        for(int i=0;i<4;i++) {
            int r=row+i*16+id, c=col+i*16+id, offset=t+half*8;
            if constexpr(Patch) {
                a[i]=b[i]=Tile{};
                #pragma unroll
                for(int u=0;u<8;u++)if(offset+u<588) {
                    if(r<n)a[i][u]=x[r*588+offset+u];
                    b[i][u]=weight[c*588+offset+u];
                }
            } else {
                a[i]=r<n?load(x+r*k+offset):Tile{};
                b[i]=load(weight+c*k+offset);
            }
        }
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int j=0;j<4;j++)sum[i][j]=dot(a[i],b[j],sum[i][j]);
        }
    }
    #pragma unroll
    for(int j=0;j<4;j++) {
        int c=col+j*16+id;
        float add=Bias?fp(bias[c]):0.f;
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int u=0;u<8;u++) {
                int r=row+i*16+half*8+u;
                if(r<n) {
                    int z=r*width+c;
                    B value=round_bf(sum[i][j][u]+add);
                    if constexpr(Residual)value=round_bf(fp(value)+fp(out[z]));
                    out[z]=value;
                }
            }
        }
    }
}

__global__ void norm(const B* x, const B* w, B* y) {
    __shared__ float sums[4];
    int i=threadIdx.x, t=blockIdx.x*1024+i;
    float sum=0;
    for(int j=0;j<1024;j+=128){float v=fp(x[t+j]);sum+=v*v;}
    for(int d=16;d;d>>=1)sum+=__shfl_xor(sum,d,32);
    if(!(i%32))sums[i/32]=sum;
    __syncthreads();
    float scale=rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/1024.f+1e-6f);
    for(int j=0;j<1024;j+=128)y[t+j]=round_bf(fp(x[t+j])*scale*fp(w[i+j]));
}

// Head-major Q,K and transposed V permit vector loads for both WMMA products.
__global__ void rotate(const B* in, B* all, int n, int width, int stride) {
    int row=blockIdx.x, i=threadIdx.x, head=blockIdx.y;
    int pos=i<16?row/width:row%width;
    float angle=pos*exp2f(-0.8304820237218406f*float(i%16));
    float s,c;
    sincosf(angle,&s,&c);
    for(int j=0;j<2;j++) {
        int p=row*3072+head*64+j*1024+i;
        float a=fp(in[p]), b=fp(in[p+32]);
        int z=(head+j*16)*64*stride+row*64+i;
        all[z]=round_bf(a*c-b*s);
        all[z+32]=round_bf(a*s+b*c);
    }
    for(int j=i;j<64;j+=32) {
        all[(2048+head*64+j)*stride+row]=in[row*3072+2048+head*64+j];
    }
    if(row==n-1)for(int j=i;j<64;j+=32)for(int t=n;t<stride;t++)all[(2048+head*64+j)*stride+t]=0;
}

// A wave owns 16 queries. K x Q^T leaves 8 key scores for one query
// in each half wave, exactly the register layout needed for P x V.
__global__ void attention(const B* all, B* out, int n, int stride) {
    int id=threadIdx.x%16, half=(threadIdx.x/16)%2;
    int first=(blockIdx.x*4+threadIdx.x/32)*16, head=blockIdx.y;
    if(first>=n)return;
    const B* q=all+head*64*stride;
    const B* k=q+1024*stride;
    const B* v=k+1024*stride;
    Tile query[4];
    #pragma unroll
    for(int j=0;j<4;j++)query[j]=first+id<n?load(q+(first+id)*64+j*16+half*8):Tile{};
    Acc result[4]{};
    float high=-INFINITY, denom=0;
    for(int t=0;t<n;t+=16) {
        Acc logits{};
        #pragma unroll
        for(int j=0;j<4;j++) {
            Tile key=t+id<n?load(k+(t+id)*64+j*16+half*8):Tile{};
            logits=dot(key,query[j],logits);
        }
        float peak=high;
        #pragma unroll
        for(int i=0;i<8;i++){
            logits[i]=t+half*8+i<n?logits[i]*0.125f:-INFINITY;
            peak=fmaxf(peak,logits[i]);
        }
        peak=fmaxf(peak,__shfl_xor(peak,16,32));
        float gain=expf(high-peak);
        high=peak;
        Tile probs{};
        float total=0;
        #pragma unroll
        for(int i=0;i<8;i++) {
            float p=expf(logits[i]-peak);
            total+=p;
            probs[i]=round_bf(p);
        }
        denom=denom*gain+(total+__shfl_xor(total,16,32));
        #pragma unroll
        for(int i=0;i<8;i++) {
            float factor=__shfl(gain,half*8+i,32);
            #pragma unroll
            for(int j=0;j<4;j++)result[j][i]*=factor;
        }
        #pragma unroll
        for(int j=0;j<4;j++)result[j]=dot(probs,load(v+(j*16+id)*stride+t+half*8),result[j]);
    }
    #pragma unroll
    for(int i=0;i<8;i++) {
        int row=first+half*8+i;
        float inv=1.f/__shfl(denom,half*8+i,32);
        if(row<n)for(int j=0;j<4;j++)
            out[row*1024+head*64+16*j+id]=round_bf(result[j][i]*inv);
    }
}

__global__ void swiglu(const B* x, B* y) {
    int j=blockIdx.x*256+threadIdx.x, r=blockIdx.y;
    const B* p=x+r*5632+j;
    float a=fp(*p);
    y[r*2816+j]=round_bf(fp(round_bf(a/(1.f+expf(-a))))*fp(p[2816]));
}
__global__ void pool(const B* x, B* y,int h,int w) {
    int p=blockIdx.y, s=(w+2)/3, f=blockIdx.x*256+threadIdx.x;
    for(int j=0;j<9;j++) {
        int r=p/s*3+j/3,c=p%s*3+j%3;
        y[p*9216+f*9+j]=r<h && c<w?x[(r*w+c)*1024+f]:0;
    }
}
__global__ void gelu(B* x) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=fp(x[i]);
    x[i]=round_bf(0.5f*v*(1.f+erff(0.7071067811865475f*v)));
}

static void check(hipError_t rc) {
    if(rc!=hipSuccess)throw std::runtime_error(std::string("Vision HIP ")+hipGetErrorString(rc));
}
void encode(const uint8_t* weights,void* scratch,const B* pixels,int h,int w,B* output,
            hipStream_t s,Trace trace) {
    if(h<=0 || w<=0 || h>3072 || w>3072 || span(h,w)>1024)throw std::invalid_argument("vision grid");
    int n=h*w,stride=(n+15)&~15;
    // At most 9,216 patches * 10,496 BF16 values during SwiGLU.
    // Place the smaller layer weights above this range.
    // The last 96 MiB can fit the largest single projection.
    B* x=static_cast<B*>(scratch);
    B* aux=x+stride*1024;
    B* wide=aux+stride*1024;
    B* bank=x+(112<<20);
    auto upload=[&](size_t offset,size_t bytes){
        check(hipMemcpyAsync(bank,weights+offset,bytes,hipMemcpyHostToDevice,s));
    };
    upload(0,1206272);
    check(hipMemcpyAsync(aux,pixels,n*588*2,hipMemcpyHostToDevice,s));
    linear<true,false,true><<<dim3(4,(n+63)/64),128,0,s>>>(aux,bank,bank+1024*588,x,n,1024,588);
    if(trace)trace(-1,x,n*1024,s);
    for(int layer=0;layer<32;layer++){
        upload(1206272+layer*25702400,25702400);
        norm<<<n,128,0,s>>>(x,bank,aux);
        linear<true,false><<<dim3(12,(n+63)/64),128,0,s>>>(aux,bank+1024,bank+3146752,wide,n,3072,1024);
        B* qkv=wide+stride*3072;
        rotate<<<dim3(n,16),32,0,s>>>(wide,qkv,n,w,stride);
        attention<<<dim3((n+63)/64,16),128,0,s>>>(qkv,aux,n,stride);
        linear<true,true><<<dim3(4,(n+63)/64),128,0,s>>>(aux,bank+3149824,bank+4198400,x,n,1024,1024);
        norm<<<n,128,0,s>>>(x,bank+4199424,aux);
        linear<false,false><<<dim3(22,(n+63)/64),128,0,s>>>(aux,bank+4200448,nullptr,wide,n,5632,1024);
        B* gated=wide+stride*5632;
        swiglu<<<dim3(11,n),256,0,s>>>(wide,gated);
        linear<false,true><<<dim3(4,(n+63)/64),128,0,s>>>(gated,bank+9967616,nullptr,x,n,1024,2816);
        if(trace)trace(layer,x,n*1024,s);
    }
    int m=((h+2)/3)*((w+2)/3);
    bank=x+(80<<20);
    upload(823683072,2048);
    norm<<<n,128,0,s>>>(x,bank,aux);
    pool<<<dim3(4,m),256,0,s>>>(aux,wide,h,w);
    B* aligned=wide+m*9216;
    upload(823685120,94382080);
    linear<true,false><<<dim3(20,(m+63)/64),128,0,s>>>(wide,bank,bank+5120*9216,aligned,m,5120,9216);
    gelu<<<20*m,256,0,s>>>(aligned);
    upload(918067200,52439040);
    linear<true,false><<<dim3(20,(m+63)/64),128,0,s>>>(aligned,bank,bank+5120*5120,wide,m,5120,5120);
    check(hipGetLastError());
    check(hipMemcpyAsync(output,wide,m*5120*2,hipMemcpyDeviceToHost,s));
    check(hipStreamSynchronize(s));
}
}
