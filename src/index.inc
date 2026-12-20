// Signed float order mapped to unsigned integer order, breaking equal scores
// by earlier position. The selection is emitted in increasing position order.
__device__ inline W order(float x){
    W v=(x==0.f)?0:__float_as_uint(x);
    return v^((v>>31)?0xffffffffu:0x80000000u);
}
template<bool blocks> __device__ void select_body(const float* score,int n,int k,int* out){
    __shared__ int hist[256],remaining,offset[256],ties[256];
    __shared__ W prefix;
    int t=threadIdx.x;
    if(!t){remaining=k;prefix=0;}
    __syncthreads();
    for(int shift=24;shift>=0;shift-=8){
        hist[t]=0;
        __syncthreads();
        W mask=shift==24?0:~0u<<(shift+8);
        for(int i=t;i<n;i+=256){
            W v=order(score[i]);
            if((v&mask)==prefix)atomicAdd(&hist[(v>>shift)&255],1);
        }
        __syncthreads();
        if(!t){
            int b=255,left=remaining;
            while(b && left>hist[b])left-=hist[b--];
            remaining=left;prefix|=W(b)<<shift;
        }
        __syncthreads();
    }
    // Transpose in tiles to make each thread own a contiguous range for
    // the prefix sums. Track exact ties separately at the cutoff.
    int size=(n+255)/256;
    // Assign whole groups of eight flags to one thread, including ties.
    // Each int encodes eight blocks of eight source positions.
    if constexpr(blocks)size=(size+7)&~7;
    int start=size*t,end=min(n,start+size);
    int a=0,b=0;
    for(int i=start;i<end;i++){
        W v=order(score[i]);a+=v>prefix;b+=v==prefix;
    }
    offset[t]=a;ties[t]=b;
    __syncthreads();
    if(!t){
        int pos=0,left=remaining;
        for(int i=0;i<256;i++){
            int count=min(ties[i],left);
            ties[i]=count;left-=count;
            int total=offset[i]+count;
            offset[i]=pos;pos+=total;
        }
    }
    __syncthreads();
    int pos=offset[t],left=ties[t],word=0;
    for(int i=start;i<end;i++){
        W v=order(score[i]);
        bool keep=v>prefix || (v==prefix && left-->0);
        if constexpr(blocks){
            word|=int(keep)<<(i&7);
            if((i&7)==7 || i+1==end){out[i>>3]=word;word=0;}
        }
        else if(keep)out[pos++]=i;
    }
}
template<bool blocks> __global__ void select_prefix(const float* score,int n,int k,int* out){
    select_body<blocks>(score,n,k,out);
}
__global__ void best_blocks(const float* scores,float* blocks,int n){
    int b=blockIdx.x*256+threadIdx.x;
    if(b*8>=n)return;
    float v=-INFINITY;
    for(int i=b*8;i<min(n,b*8+8);i++)v=fmaxf(v,scores[i]);
    blocks[b]=b==(n-1)/8?INFINITY:v;
}
void select_index(Index* idx,int n,int layer,Stream s){
    if(layer==20 && n>16384){
        int blocks=(n+7)/8;
        best_blocks<<<(blocks+255)/256,256,0,s>>>(idx->scores,idx->blocks,n);
        select_prefix<true><<<1,256,0,s>>>(idx->blocks,blocks,2048,idx->keep);
    }
    select_prefix<false><<<1,256,0,s>>>(idx->scores,n,512,idx->selected);
}
template<int width> __global__ void index_projection(const U* w,const U* x,U* out){
    int row=4*blockIdx.x+threadIdx.x/32,lane=threadIdx.x&31;
    float v=0;
    for(int i=lane;i<width;i+=32)v+=widen(x[i])*widen(w[row*width+i]);
    v=sum(v);
    if(!lane)out[row]=narrow(v);
}
__device__ __forceinline__ void index_rotate_body(const U* src,U* dst,int pos){
    int i=threadIdx.x;
    const U* x=src+128*blockIdx.x;
    float v=widen(x[i]);
    if(i>=64 && pos){
        int j=(i-64)/2;
        float freq=powf(160000.f,-j*(1.f/32.f));
        constexpr float ratio=65536.f/(2.f*3.141592653589793f);
        float lo=floorf(32.f*logf(ratio/32.f)/logf(160000.f));
        float hi=ceilf(32.f*logf(ratio)/logf(160000.f));
        float ramp=fmaxf(0.f,fminf(1.f,(j-lo)/(hi-lo)));
        float sn,cs;sincosf(freq*(1.f-ramp+ramp/16.f)*pos,&sn,&cs);
        v=widen(narrow(v*cs+((i&1)?1.f:-1.f)*widen(x[i^1])*sn));
    }
    __syncthreads();
    float top=fmaxf(fabsf(v),6.f/16777216.f);
    for(int j=16;j;j>>=1)top=fmaxf(top,__shfl_xor(top,j,32));
    W bits=__float_as_uint(top/6.f);
    float factor=__uint_as_float((bits+0x7fffffu)&0xff800000u);
    dst[128*blockIdx.x+i]=narrow(discrete(v/factor,true)*factor);
}
__global__ void index_rotate(const U* src,U* dst,int pos,int step){
    int offset=blockIdx.y*blockDim.x*gridDim.x;
    index_rotate_body(src+offset,dst+offset,pos+blockIdx.y*step);
}
// Each wave scores one position, one query head per lane. The key is
// shared across all 32 heads, query values are [dimension, head] in LDS.
__device__ void score_impl(const U* query,const U* weights,const int* keep,float* scores,const U* keys,int n,bool filter){
    __shared__ float q[128][32];
    int lane=threadIdx.x&31;
    for(int i=threadIdx.x;i<4096;i+=256)q[i%128][i/128]=widen(query[i]);
    __syncthreads();
    int p=blockIdx.x*8+threadIdx.x/32;
    if(p>=n)return;
    if(filter && !(keep[blockIdx.x>>3] & (1<<(blockIdx.x&7)))){
        if(!lane)scores[p]=-INFINITY;
        return;
    }
    float v=0;
    #pragma unroll 8
    for(int j=0;j<128;j++)v+=q[j][lane]*widen(keys[p*128+j]);
    float z=sum(fmaxf(0.f,widen(narrow(v)))*widen(weights[lane]));
    if(!lane)scores[p]=z;
}
__global__ void score_positions(Index* idx,const U* keys,int n,bool filter){
    score_impl(idx->q,idx->weight,idx->keep,idx->scores,keys,n,filter);
}
#include "index_matrix.inc"
void index_step(State* a,const Layer& l,int pos,int ratio,Stream s,int mode,bool projected){
    int n=(pos+1)/ratio;
    Index* idx=l.idx;
    if(l.ik && (pos+1)%ratio==0){
        index_projection<512><<<32,128,0,s>>>(l.ik,a->latent,idx->key);
        rms<128><<<1,256,0,s>>>(idx->key,l.inorm);
        index_rotate<<<1,128,0,s>>>(idx->key,l.keys+(n-1)*128,pos+1-ratio,0);
    }
    if(n<=512)return;
    if(!projected)index_projection<1280><<<1024,128,0,s>>>(l.iq,a->qr,idx->q);
    index_rotate<<<32,128,0,s>>>(idx->q,idx->q,pos,0);
    if(!projected)index_projection<5120><<<8,128,0,s>>>(l.iweights,a->x,idx->weight);
    if(mode&256){
        Prompt p{};
        p.temp=idx->q;p.scratch=idx->weight;p.keep=idx->keep;p.idx=idx;p.start=pos;
        score_matrix<<<(n+127)/128,128,0,s>>>(p,l.keys,0,ratio,l.index);
    }else score_positions<<<(n+7)/8,256,0,s>>>(idx,l.keys,n,l.index>20 && n>16384);
    select_index(idx,n,l.index,s);
}

