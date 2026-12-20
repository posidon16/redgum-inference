// Decode only. Transpose eight adjacent keys per group during the
// existing key gather. This keeps the original ordered sums per head.
using Eight=U __attribute__((ext_vector_type(8)));
__device__ inline Eight* tiles(State* a){
    return reinterpret_cast<Eight*>(a->attn_rows);
}
static_assert(offsetof(State,attn_rows)%alignof(Eight)==0);
__global__ void prepare_eight(State* a,const U* ring,const U* extra,const int* indices,
                              int pos,int ratio,int nw,int n){
    int t=threadIdx.x;
    if(blockIdx.x<32){
        U* q=a->qb+blockIdx.x*512;
        U x=narrow(rotated(q,t,pos,ratio!=0));
        __syncthreads();
        q[t]=x;
        return;
    }
    int group=blockIdx.x-32;
    Eight v;
    #pragma unroll
    for(int i=0;i<8;i++){
        int j=8*group+i;
        v[i]=j<n?keyptr(ring,extra,indices,j,pos+1-nw,nw,-1)[t]:0;
    }
    tiles(a)[group*512+t]=v;
}
__device__ __forceinline__ void score_eight_body(State* a,int n){
    int t=threadIdx.x;
    int lane=t&31,h=blockIdx.y,group=4*blockIdx.x+t/32;
    if(group*8>=n)return;
    const U* q=a->qb+h*512;
    float d[8]={};
    #pragma unroll 4
    for(int j=lane;j<512;j+=32){
        Eight k=tiles(a)[group*512+j];
        #pragma unroll
        for(int i=0;i<8;i++)d[i]+=widen(q[j])*widen(k[i]);
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        float v=sum(d[i])*0.04419417382415922f;
        if(!lane && group*8+i<n)a->logits[h*641+group*8+i]=v;
    }
}
__global__ void score_eight(State* a,int n){score_eight_body(a,n);}
template<int D> __device__ __forceinline__ void values_eight_body(State* a,int n,int pos,int ratio){
    int h=blockIdx.y,t=threadIdx.x+blockIdx.x*blockDim.x;
    U* p=a->qb+512*h;
    const float* scores=a->logits+h*641;
    float v=0;
    int j=0;
    for(;j+D<=n;j+=D){
        Eight row[D/8];
        float w[D];
        #pragma unroll
        for(int i=0;i<D/8;i++)row[i]=tiles(a)[(j/8+i)*512+t];
        #pragma unroll
        for(int i=0;i<D;i++)w[i]=scores[j+i];
        #pragma unroll
        for(int i=0;i<D;i++)v+=w[i]*widen(row[i/8][i%8]);
    }
    for(;j<n;j+=8){
        Eight row=tiles(a)[j/8*512+t];
        #pragma unroll
        for(int i=0;i<8;i++)if(j+i<n)v+=scores[j+i]*widen(row[i]);
    }
    p[t]=narrow(v/scores[640]);
    __syncthreads();
    float out=widen(narrow(rotated(p,t,-pos,ratio!=0)));
    __syncthreads();
    p[t]=roundtrip<false>(out);
}

template<int D> __global__ void values_eight(State* a,int n,int pos,int ratio){
    values_eight_body<D>(a,n,pos,ratio);
}
