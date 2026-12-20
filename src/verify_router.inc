// Keep each position's 160 ordered FP32 FMAs per lane and the original
// wave reduction. Tile only the independent positions of the verification
// block. A partial last tile never dereferences a missing row.
template<int Tile,int Roll>
__global__ void router_tile(State* a,const U* __restrict__ w,int n){
    int id=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    int base=blockIdx.y*Tile;
    float sums[Tile]{};
    #pragma unroll Roll
    for(int i=lane;i<5120;i+=32){
        float wt=widen(w[5120*id+i]);
        #pragma unroll
        for(int j=0;j<Tile;j++)
            if(base+j<n)sums[j]=fmaf(wt,widen(a[base+j].work.x[i]),sums[j]);
    }
    #pragma unroll
    for(int j=0;j<Tile;j++)if(base+j<n){
        float v=ds::sum(sums[j]);
        if(!lane)a[base+j].score[id]=v;
    }
}
template<int N,int Roll,int Waves=4>
__global__ void router_fixed(State* a,const U* __restrict__ w){
    int id=blockIdx.x*Waves+threadIdx.x/32,lane=threadIdx.x&31;
    float sums[N]{};
    #pragma unroll Roll
    for(int i=lane;i<5120;i+=32){
        float wt=widen(w[5120*id+i]);
        #pragma unroll
        for(int j=0;j<N;j++)sums[j]=fmaf(wt,widen(a[j].work.x[i]),sums[j]);
    }
    #pragma unroll
    for(int j=0;j<N;j++){
        float v=ds::sum(sums[j]);
        if(!lane)a[j].score[id]=v;
    }
}
template<int Roll> void fixed_router(State* a,const U* w,int n,Stream s){
    switch(n){
        case 1:router_fixed<1,Roll><<<96,128,0,s>>>(a,w);break;
        case 2:router_fixed<2,Roll><<<96,128,0,s>>>(a,w);break;
        case 3:router_fixed<3,Roll><<<96,128,0,s>>>(a,w);break;
        case 4:router_fixed<4,Roll><<<96,128,0,s>>>(a,w);break;
        case 5:router_fixed<5,Roll><<<96,128,0,s>>>(a,w);break;
        case 6:router_fixed<6,Roll><<<96,128,0,s>>>(a,w);break;
        default:throw std::runtime_error("router row count");
    }
}
void trial_router(State* a,const U* w,int n,int mode,Stream s){
    if(n<1 || n>6)throw std::runtime_error("router probe shape");
    switch(mode){
        case 0:score_rows<<<96,128,0,s>>>(a,w,n);break;
        case 1:router_tile<1,32><<<dim3(96,n),128,0,s>>>(a,w,n);break;
        case 2:router_tile<2,16><<<dim3(96,(n+1)/2),128,0,s>>>(a,w,n);break;
        case 3:router_tile<3,16><<<dim3(96,(n+2)/3),128,0,s>>>(a,w,n);break;
        case 4:fixed_router<8>(a,w,n,s);break;
        case 5:fixed_router<16>(a,w,n,s);break;
        case 6:fixed_router<32>(a,w,n,s);break;
        default:throw std::runtime_error("router probe mode");
    }
}
