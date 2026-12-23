namespace verify {
__device__ inline float rot_pair(float v,int j,int pos,bool yarn){

    if(j<448 || !pos)return v;
    int i=(j-448)/2;
    float freq=powf(yarn?160000.f:10000.f,-i*(1.f/32.f));
    if(yarn){
        constexpr float ratio=65536.f/(2.f*3.141592653589793f);
        float lo=floorf(32.f*logf(ratio/32.f)/logf(160000.f));
        float hi=ceilf(32.f*logf(ratio)/logf(160000.f));
        float ramp=fmaxf(0.f,fminf(1.f,(i-lo)/(hi-lo)));
        freq*=1.f-ramp+ramp/16.f;
    }
    float sine,cosine;sincosf(freq*pos,&sine,&cosine);
    return v*cosine+((j&1)?1.f:-1.f)*__shfl_xor(v,1,32)*sine;
}

struct Positions {int at[width];};
__device__ __forceinline__ int position(int start,int t){return start+t;}
__device__ __forceinline__ int position(const Positions& starts,int t){return starts.at[t];}
// Fold adjacent column pairs at offsets 16, 8 and 4. The last two
// steps finish in subgroups of four. Each output sees the same order
// of additions as the original lane-zero butterfly.
template<int Columns> __device__ __forceinline__ void fold_keys(float* d,int lane){
    constexpr int stride=Columns*2;
    #pragma unroll
    for(int i=0;i<Columns/2;i++){
        float a=d[2*i],b=d[2*i+1];
        float remote=__shfl_xor(lane&stride ? a:b,stride,32);
        d[i]=lane&stride ? remote+b:a+remote;
    }
    if constexpr(Columns>2)fold_keys<Columns/2>(d,lane);
    else{
        d[0]+=__shfl_xor(d[0],2,32);
        d[0]+=__shfl_xor(d[0],1,32);
    }
}

template<int Heads,int Roll,int Waves,class P> __global__ void score_group(State* a,P start,int ratio){
    int z=blockIdx.z, n=length(position(start,z)+1,ratio);
    int lane=threadIdx.x&31, h=blockIdx.y*Heads, group=blockIdx.x*Waves+threadIdx.x/32;
    if(group*8>=n)return;
    a+=z;
    float d[Heads][8]={};
    #pragma unroll Roll
    for(int j=lane;j<512;j+=32){
        ds::Eight k=ds::tiles(a)[group*512+j];
        #pragma unroll
        for(int b=0;b<Heads;b++){
            float q=ds::widen(a->qb[(h+b)*512+j]);
            #pragma unroll
            for(int i=0;i<8;i++)d[b][i]+=q*ds::widen(k[i]);
        }
    }
    #pragma unroll
    for(int b=0;b<Heads;b++){
        fold_keys<8>(d[b],lane);
        // The high lane bits select the surviving key in reverse order.
        int col=(lane>>4)|((lane>>2)&2)|(lane&4);
        if(!(lane&3) && group*8+col<n)
            a->logits[(h+b)*641+group*8+col]=d[b][0]*0.04419417382415922f;
    }
}
template<int Heads,int D,class P> __global__ void values_group(State* a,P start,int ratio){
    int pos=position(start,blockIdx.z),n=length(pos+1,ratio);
    int h=blockIdx.y*Heads,t=threadIdx.x+blockIdx.x*32;
    a+=blockIdx.z;
    float v[Heads]={};
    const float* scores=a->logits+641*h;
    int j=0;
    for(;j+D<=n;j+=D){
        ds::Eight row[D/8];
        #pragma unroll
        for(int i=0;i<D/8;i++)row[i]=ds::tiles(a)[(j/8+i)*512+t];
        #pragma unroll
        for(int b=0;b<Heads;b++){
            #pragma unroll
            for(int i=0;i<D;i++)v[b]+=scores[b*641+j+i]*ds::widen(row[i/8][i%8]);
        }
    }
    for(;j<n;j+=8){
        ds::Eight row=ds::tiles(a)[j/8*512+t];
        #pragma unroll
        for(int b=0;b<Heads;b++){
            #pragma unroll
            for(int i=0;i<8;i++)if(j+i<n)v[b]+=scores[b*641+j+i]*ds::widen(row[i]);
        }
    }
    #pragma unroll
    for(int b=0;b<Heads;b++){
        float tmp=ds::widen(ds::narrow(v[b]/scores[b*641+640]));
        float out=ds::widen(ds::narrow(rot_pair(tmp,t,-pos,ratio!=0)));
        a->qb[(h+b)*512+t]=ds::roundtrip<false>(out);
    }
}

// Each block covers two heads and one 256-column half. Compute the
// normalizer locally so the only global writes are the final values.
// The score buffer stays read-only across both halves. Match the
// original denominator tree and the serial key order within each column.
__global__ void joint_values(State* a,const float* sink,int start,int ratio){
    constexpr int Heads=2,Cols=256,D=32;
    const int pos=position(start,blockIdx.z);
    int n=length(pos+1,ratio);
    const int h=blockIdx.x*Heads;
    int t=threadIdx.x,lane=t&31;
    a+=blockIdx.z;
    __shared__ float weights[Heads][640],high[Heads][8];
    float sums[Heads],mx[Heads],v[Heads]={};
    #pragma unroll
    for(int b=0;b<Heads;b++){
        const float* row=a->logits+641*(h+b);
        float z=sink[h+b];
        #pragma unroll
        for(int i=0;i<3;i++){
            if(t+256*i<n)z=fmaxf(row[t+256*i],z);
        }
        #pragma unroll
        for(int j=16;j;j>>=1)z=fmaxf(z,__shfl_xor(z,j,32));
        if(!lane)high[b][t>>5]=z;
    }
    __syncthreads();
    #pragma unroll
    for(int b=0;b<Heads;b++){
        float z=high[b][lane&7];
        #pragma unroll
        for(int j=4;j;j>>=1)z=fmaxf(z,__shfl_xor(z,j,32));
        mx[b]=z;
    }
    // Keep the live score array read-only. The reduced denominator
    // is uniform for this entire group and column ownership is unique.
    #pragma unroll
    for(int b=0;b<Heads;b++){
        const float* row=a->logits+641*(h+b);
        float d=0;
        #pragma unroll
        for(int i=0;i<3;i++){
            int j=t+256*i;
            if(j<n){
                float w=expf(row[j]-mx[b]);
                weights[b][j]=w;
                d+=w;
            }
        }
        sums[b]=ds::total<256>(d)+expf(sink[h+b]-mx[b]);
    }
    int col=t+blockIdx.y*Cols,j=0;
    for(;j+D<=n;j+=D){
        ds::Eight row[D/8];
        #pragma unroll
        for(int i=0;i<D/8;i++)row[i]=ds::tiles(a)[(j/8+i)*512+col];
        #pragma unroll
        for(int b=0;b<Heads;b++){
            #pragma unroll
            for(int i=0;i<D;i++)v[b]+=weights[b][j+i]*ds::widen(row[i/8][i%8]);
        }
    }
    for(;j<n;j+=8){
        ds::Eight row=ds::tiles(a)[j/8*512+col];
        #pragma unroll
        for(int b=0;b<Heads;b++){
            #pragma unroll
            for(int i=0;i<8;i++)if(j+i<n)v[b]+=weights[b][j+i]*ds::widen(row[i]);
        }
    }
    #pragma unroll
    for(int b=0;b<Heads;b++){
        float tmp=ds::widen(ds::narrow(v[b]/sums[b]));
        float out=ds::widen(ds::narrow(rot_pair(tmp,col,-pos,ratio!=0)));
        a->qb[(h+b)*512+col]=ds::roundtrip<false>(out);
    }
}
}
