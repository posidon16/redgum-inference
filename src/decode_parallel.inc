// A single-token attention operation. Split the scores across workgroups.
// One wave retains the original 16 contributions per lane per key, and
// the probability and value sums retain the original reduction order.
template<bool gather>
__global__ void prepare_keys(State* a,const U* ring,const U* extra,const int* indices,
                             int pos,int ratio,int nw){
    int i=blockIdx.x,t=threadIdx.x;
    if(i<32){
        U* q=a->qb+i*512;
        U x=narrow(rotated(q,t,pos,ratio!=0));
        __syncthreads();
        q[t]=x;
    }else if constexpr(gather){
        int key=i-32;
        auto p=keyptr(ring,extra,indices,key,pos+1-nw,nw,-1);
        a->attn_rows[key][t]=p[t];
    }
}
template<bool packed> __global__ void row_scores(State* a,const U* ring,const U* extra,
                                                const int* indices,int off,int nw,int n){
    int t=threadIdx.x,lane=t&31;
    int i=blockIdx.x*8+t/32,h=blockIdx.y;
    if(i>=n)return;
    const U* key=packed?a->attn_rows[i]:keyptr(ring,extra,indices,i,off,nw,-1);
    const U* q=a->qb+512*h;
    float d=0;
    #pragma unroll
    for(int j=lane;j<512;j+=32)d+=widen(q[j])*widen(key[j]);
    d=sum(d)*0.04419417382415922f;
    if(!lane)a->logits[h*641+i]=d;
}
__device__ __forceinline__ void probability_body(State* a,const float* sink,int n){
    int h=blockIdx.x,t=threadIdx.x,lane=t&31;
    float* row=a->logits+641*h;
    float mx=sink[h];
    for(int i=t;i<n;i+=256)mx=fmaxf(row[i],mx);
    #pragma unroll
    for(int j=16;j;j>>=1)mx=fmaxf(mx,__shfl_xor(mx,j,32));
    __shared__ float high[8];
    if(!lane)high[t>>5]=mx;
    __syncthreads();
    mx=high[lane%8];
    #pragma unroll
    for(int j=4;j;j>>=1)mx=fmaxf(mx,__shfl_xor(mx,j,32));
    float v=0;
    for(int i=t;i<n;i+=256){
        float w=expf(row[i]-mx);
        row[i]=w;
        v+=w;
    }
    float den=total<256>(v)+expf(sink[h]-mx);
    if(!t)row[640]=den;
}
__global__ void probability(State* a,const float* sink,int n){
    probability_body(a,sink,n);
}
template<int D> __global__ void ordered_values(State* a,int n,int pos,int ratio){
    const int h=blockIdx.y,t=threadIdx.x+blockIdx.x*blockDim.x;
    U* p=a->qb+512*h;
    const float* scores=a->logits+h*641;
    float v=0;
    int j=0;
    for(;j+D<=n;j+=D){
        float w[D],x[D];
        #pragma unroll
        for(int i=0;i<D;i++){
            w[i]=scores[j+i];x[i]=widen(a->attn_rows[j+i][t]);
        }
        #pragma unroll
        for(int i=0;i<D;i++)v+=w[i]*x[i];
    }
    for(;j<n;j++)v+=scores[j]*widen(a->attn_rows[j][t]);
    p[t]=narrow(v/scores[640]);
    __syncthreads();
    float out=widen(narrow(rotated(p,t,-pos,ratio!=0)));
    __syncthreads();
    p[t]=roundtrip<false>(out);
}
#include "decode_eight.inc"
void decode_attention(State* a,const Layer& l,int pos,Stream s,int mode){
    int ratio=l.index<2?0:l.index<20?2:1;
    const int* indices=ratio && (pos+1)/ratio>512?l.idx->selected:nullptr;
    int nw=std::min(128,pos+1),n=nw+(ratio?std::min(512,(pos+1)/ratio):0);
    if((mode&4096) && n==640){
        prepare_eight<<<32+(n+7)/8,512,0,s>>>(a,l.ring,l.compressed,indices,pos,ratio,nw,n);
        if(mode&8192)score_eight<<<dim3((n+31)/32,32),128,0,s>>>(a,n);
        else row_scores<false><<<dim3((n+7)/8,32),256,0,s>>>(a,l.ring,l.compressed,indices,pos+1-nw,nw,n);
        probability<<<32,256,0,s>>>(a,l.sink,n);
        if(mode&65536)values_eight<64><<<dim3(16,32),32,0,s>>>(a,n,pos,ratio);
        else if(mode&32768)values_eight<32><<<dim3(8,32),64,0,s>>>(a,n,pos,ratio);
        else if(mode&16384)values_eight<16><<<dim3(16,32),32,0,s>>>(a,n,pos,ratio);
        else values_eight<32><<<dim3(16,32),32,0,s>>>(a,n,pos,ratio);
    }else if(mode&1024){
        prepare_keys<true><<<32+n,512,0,s>>>(a,l.ring,l.compressed,indices,pos,ratio,nw);
        row_scores<true><<<dim3((n+7)/8,32),256,0,s>>>(a,l.ring,l.compressed,indices,pos+1-nw,nw,n);
        probability<<<32,256,0,s>>>(a,l.sink,n);
        if(mode&2048)ordered_values<32><<<dim3(16,32),32,0,s>>>(a,n,pos,ratio);
        else ordered_values<16><<<dim3(8,32),64,0,s>>>(a,n,pos,ratio);
    }else if(mode&512){
        prepare_keys<false><<<32,512,0,s>>>(a,l.ring,l.compressed,indices,pos,ratio,nw);
        row_scores<false><<<dim3((n+7)/8,32),256,0,s>>>(a,l.ring,l.compressed,indices,pos+1-nw,nw,n);
        probability<<<32,256,0,s>>>(a,l.sink,n);
        decode_values<<<dim3(8,32),64,0,s>>>(a->qb,l.ring,l.compressed,indices,pos,ratio,a->logits);
    }else if(mode&128){
        attend<2><<<32,256,0,s>>>(a->qb,l.sink,l.ring,l.compressed,indices,pos,ratio,-1,a->logits);
        decode_values<<<dim3(8,32),64,0,s>>>(a->qb,l.ring,l.compressed,indices,pos,ratio,a->logits);
    }else if(mode&64)attend<1><<<32,256,0,s>>>(a->qb,l.sink,l.ring,l.compressed,indices,pos,ratio,-1);
    else attend<0><<<32,256,0,s>>>(a->qb,l.sink,l.ring,l.compressed,indices,pos,ratio,-1);
}
