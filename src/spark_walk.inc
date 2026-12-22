// A coalesced read of the peer's vocabulary half is a separate option.
// Each state has a full-size logits array but only the first half is
// populated by that rank's local head.
__global__ void peer_scores(Device d,const State* peer){
    int t=blockIdx.y;
    int i=blockIdx.x*256+threadIdx.x;
    if(i<V/2)d.a[t].logits[V/2+i]=peer[t].logits[i];
}
template<bool local,bool stop>
__global__ void transition(Device d,const State* peer,int anchor,int t,float threshold){
    if constexpr(stop)if(t && d.margin[t-1]<threshold)return;
    int prev=t?d.path[t-1]:anchor;
    int r=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31;
    using Vec=U __attribute__((ext_vector_type(8)));
    Vec a,b;
    __builtin_memcpy(&a,d.prev+prev*256+lane*8,16);
    __builtin_memcpy(&b,d.next+r*256+lane*8,16);
    float acc=0;
    #pragma unroll
    for(int j=0;j<8;j++)acc=fmaf(widen(a[j]),widen(b[j]),acc);
    float score=ds::sum(acc);
    if(!lane){
        const float z=local || r<V/2?d.a[t].logits[r]:peer[t].logits[r-V/2];
        d.scores[t*V+r]=score+z;
    }
}
// Preserve ties including the runner-up. A second score equal to the
// maximum must produce a zero gap. Store indices as exact FP32 integers
// in the draft's now-idle raw projection workspace.
struct Leaders{
    float first,second;
    int id;
    __device__ void add(float a,float b,int j){
        if(a>first || (a==first && j<id)){
            second=fmaxf(first,b);first=a;id=j;
        }else second=fmaxf(second,a);
    }
};
template<bool final,bool stop>__global__ void top_two(Device d,int t,float threshold){
    if constexpr(stop)if(t && d.margin[t-1]<threshold){
        if(final && !threadIdx.x){d.path[t]=0;d.margin[t]=0.f;}
        return;
    }
    int i=threadIdx.x;
    float* tmp=d.a[t].raw;
    Leaders v{-__builtin_inff(),-__builtin_inff(),V};
    if constexpr(final)v={tmp[i],tmp[i+256],int(tmp[i+512])};
    else for(int j=blockIdx.x*256+i;j<V;j+=256*256)
        v.add(d.scores[t*V+j],-__builtin_inff(),j);
    __shared__ Leaders lanes[256];
    lanes[i]=v;
    for(int k=128;k;k/=2){
        __syncthreads();
        if(i<k){
            auto q=lanes[i+k];
            v.add(q.first,q.second,q.id);
            lanes[i]=v;
        }
    }
    if(!i){
        if constexpr(final){d.path[t]=v.id;d.margin[t]=v.first-v.second;}
        else{
            tmp[blockIdx.x]=v.first;
            tmp[256+blockIdx.x]=v.second;
            tmp[512+blockIdx.x]=float(v.id);
        }
    }
}
template<bool local,bool stop>
void walk_grouped(Device d,const State* peer,int anchor,Stream s,float threshold){
    for(int t=0;t<N;t++){
        transition<local,stop><<<V/8,256,0,s>>>(d,peer,anchor,t,threshold);
        top_two<false,stop><<<256,256,0,s>>>(d,t,threshold);
        top_two<true,stop><<<1,256,0,s>>>(d,t,threshold);
    }
}
template<int Rows,int Unroll,bool indexed>
__device__ __forceinline__ float transition_dot(Device d,int anchor,int t,int lane,int first,int token){
    int prev=t?d.path[t-1]:anchor;
    using Vec=U __attribute__((ext_vector_type(8)));
    Vec a;
    __builtin_memcpy(&a,d.prev+prev*256+lane*8,16);
    float result=0.f;
    #pragma unroll Unroll
    for(int j=0;j<Rows;j++){
        Vec b;
        int id=indexed?__shfl(token,j,32):first+j;
        __builtin_memcpy(&b,d.next+id*256+lane*8,16);
        float acc=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)acc=fmaf(widen(a[i]),widen(b[i]),acc);
        float score=ds::sum(acc);
        // Lane zero is the original reduction. Other lanes have
        // different rounding orders, so broadcast the lane-zero bits.
        float final=__shfl(score,0,32);
        if(j==lane)result=final;
    }
    return result;
}

// Every lane fetches its own contiguous logit once. The wave then
// performs each full transition dot in the original arithmetic order.
template<int Rows,int Unroll,bool indexed=false> __global__ void strip(Device d,const State* peer,int anchor,int t,float threshold){
    constexpr int half=indexed?draft_rows:V/2;
    static_assert(half%Rows==0 && Rows<=32);
    if(t && d.margin[t-1]<threshold)return;
    int first=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*Rows;
    if(first>=2*half)return;
    int lane=threadIdx.x&31;
    const float* z=first<half?d.a[t].logits+first:peer[t].logits+(first-half);
    int token=indexed && lane<Rows?d.indices[first+lane]:0;
    float bias=lane<Rows?z[lane]:0.f;
    float result=transition_dot<Rows,Unroll,indexed>(d,anchor,t,lane,first,token);
    if(lane<Rows)d.scores[t*V+first+lane]=result+bias;
}
template<int Rows,int Unroll,int T>
void strips(Device d,const State* peer,int anchor,Stream s,float threshold){
    for(int t=0;t<N;t++){
        constexpr int per=Rows*(T/32);
        strip<Rows,Unroll><<<(V+per-1)/per,T,0,s>>>(d,peer,anchor,t,threshold);
        top_two<false,true><<<256,256,0,s>>>(d,t,threshold);
        top_two<true,true><<<1,256,0,s>>>(d,t,threshold);
    }
}

template<int K>
__device__ __forceinline__ Leaders combine(Leaders a){
    #pragma unroll
    for(int k=K/2;k;k/=2){
        auto first=__shfl_xor(a.first,k,32);
        auto second=__shfl_xor(a.second,k,32);
        auto idx=__shfl_xor(a.id,k,32);
        a.add(first,second,idx);
    }
    return a;
}
template<int B,int T,bool last,bool indexed=false>
__global__ void pick(Device d,int t,float threshold){
    static_assert(T>=32 && T<=1024 && (T&(T-1))==0 && (!last || B==T));
    static_assert(3*B<=sizeof(State::raw)/sizeof(float));
    int i=threadIdx.x;
    if(t && d.margin[t-1]<threshold){
        if(last && !i){d.margin[t]=0;d.path[t]=0;}
        return;
    }
    float* tmp=d.a[t].raw;
    Leaders v{-__builtin_inff(),-__builtin_inff(),V};
    if constexpr(last)v={tmp[i],tmp[i+B],int(tmp[i+2*B])};
    else{
        #pragma unroll
        for(int offset=0;offset<(indexed?2*draft_rows:V);offset+=B*T){
            int j=blockIdx.x*T+i+offset;
            if(j<(indexed?2*draft_rows:V))v.add(d.scores[t*V+j],-__builtin_inff(),indexed?d.indices[j]:j);
        }
    }
    v=combine<32>(v);
    __shared__ Leaders waves[T/32];
    if(!(i&31))waves[i/32]=v;
    __syncthreads();
    if(i<32){
        if(i<T/32)v=waves[i];
        v=combine<T/32>(v);
        if(!i){
            if constexpr(last){d.path[t]=v.id;d.margin[t]=v.first-v.second;}
            else{
                tmp[blockIdx.x]=v.first;
                tmp[B+blockIdx.x]=v.second;
                tmp[2*B+blockIdx.x]=float(v.id);
            }
        }
    }
}
template<int B,int T,bool indexed=false>
void select_path(Device d,const State* peer,int anchor,Stream s,float threshold,int count=N){
    for(int t=0;t<count;t++){
        constexpr int rows=indexed?2*draft_rows:V;
        strip<16,4,indexed><<<rows/64,128,0,s>>>(d,peer,anchor,t,threshold);
        pick<B,T,false,indexed><<<B,T,0,s>>>(d,t,threshold);
        pick<B,B,true><<<1,B,0,s>>>(d,t,threshold);
    }
}

// Only project the requested DSpark rows. Return original token IDs to
// the Markov chain and to the target, including in the case of tied logits.
__global__ void indexed_projection(State* a,ds::Quant w,const int* indices,int base){
    int lane=threadIdx.x%32,q=blockIdx.x*4+threadIdx.x/32;
    int row=indices[q]-base;
    float sums[N]={};
    #pragma unroll 1
    for(int col=lane*8;col<w.width;col+=256){
        float values[8];
        ds::native_coefficients<ds::bf16_head>(w,row,col,values);
        verify::accumulate<N,true>(sums,a,offsetof(State,x),col,values);
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float v=ds::sum(sums[t]);
        if(!lane)a[t].logits[q]=v;
    }
}
void indexed_head(Device d,ds::Quant w,int r,Stream s){
    if(w.bits!=ds::bf16_head || w.rows!=V/2 || w.width!=H || r<0 || r>1)
        throw std::runtime_error("draft vocabulary geometry");
    verify::prepare_head<<<N,256,0,s>>>(d.a,d.outnorm);
    indexed_projection<<<draft_rows/4,128,0,s>>>(d.a,w,d.indices+r*draft_rows,r*V/2);
}
// Each of the original 256 partial reductions compares 128 entries
// per rank. Preserve those groups and the runner-up for confidence
// calculations, without writing and reading a second score vector.
__global__ void indexed_peaks(Device d,const State* peer,int anchor,int t,float threshold){
    constexpr int rows=16,waves=16,per_rank=rows*waves/2;
    static_assert(draft_rows==per_rank*peak_blocks);
    if(t && d.margin[t-1]<threshold)return;
    int i=threadIdx.x,lane=i&31,wave=i>>5;
    bool right=wave>=waves/2;
    int base=blockIdx.x*per_rank+(wave%(waves/2))*rows;
    int at=base+(right?draft_rows:0);
    int id=lane<rows?d.indices[at+lane]:0;
    float bias=lane<rows?(right?peer:d.a)[t].logits[base+lane]:0.f;
    float score=transition_dot<rows,8,true>(d,anchor,t,lane,at,id);
    Leaders v{score+bias,-__builtin_inff(),id};
    v=combine<rows>(v);
    __shared__ Leaders best[waves];
    if(!lane)best[wave]=v;
    __syncthreads();
    if(i<32){
        if(i<waves)v=best[i];
        v=combine<waves>(v);
        if(!i){
            float* tmp=d.a[t].raw;
            tmp[blockIdx.x]=v.first;
            tmp[blockIdx.x+peak_blocks]=v.second;
            tmp[blockIdx.x+2*peak_blocks]=float(v.id);
        }
    }
}
void indexed_walk(Device d,const State* peer,int anchor,Stream s,float threshold){
    for(int t=0;t<N;t++){
        indexed_peaks<<<peak_blocks,512,0,s>>>(d,peer,anchor,t,threshold);
        pick<peak_blocks,peak_blocks,true><<<1,peak_blocks,0,s>>>(d,t,threshold);
    }
}

void test_walk(Device d,const State* peer,int anchor,Stream s,int variant,float threshold){
    if(variant==0){walk(d,peer,anchor,s);return;}
    if(variant&2)peer_scores<<<dim3((V/2+255)/256,N),256,0,s>>>(d,peer);
    switch(variant){
        case 1:walk_grouped<false,false>(d,peer,anchor,s,0.f);break;
        case 2:
            for(int t=0;t<N;t++){
                transition<true,false><<<V/8,256,0,s>>>(d,peer,anchor,t,0.f);
                best<<<1,256,0,s>>>(d,t);
            }
            break;
        case 3:walk_grouped<true,false>(d,peer,anchor,s,0.f);break;
        case peak_walk:select_path<peak_blocks,128>(d,peer,anchor,s,threshold);break;
        case 7:walk_grouped<true,true>(d,peer,anchor,s,threshold);break;
        default:throw std::runtime_error("draft walk variant");
    }
}
