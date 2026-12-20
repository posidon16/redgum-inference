// Keep the link sums bitwise compatible with the single-row projection.
template<int T,int R> __global__ void mix_tile(Frame* f,Link l,int n){
    int first=blockIdx.y*T;
    int base=blockIdx.x*R;
    float v[T][R]{};
    int rows[T];
    #pragma unroll
    for(int i=0;i<T;i++)rows[i]=min(n-1,first+i);
    #pragma unroll 4
    for(int j=threadIdx.x;j<20480;j+=256){
        float x[T],y[R];
        #pragma unroll
        for(int i=0;i<T;i++)x[i]=widen(reinterpret_cast<const U*>(f[rows[i]].h)[j]);
        #pragma unroll
        for(int r=0;r<R;r++)y[r]=l.fn[(base+r)*20480+j];
        #pragma unroll
        for(int i=0;i<T;i++)
            #pragma unroll
            for(int r=0;r<R;r++)v[i][r]+=x[i]*y[r];
    }
    __shared__ float ps[T*R][8];
    int lane=threadIdx.x&31,group=threadIdx.x/32;
    #pragma unroll
    for(int i=0;i<T;i++)
        #pragma unroll
        for(int r=0;r<R;r++){
            float t=sum(v[i][r]);
            if(!lane)ps[i*R+r][group]=t;
        }
    __syncthreads();
    for(int j=group;j<T*R;j+=8){
        float z=sum(lane<8?ps[j][lane]:0.f);
        if(!lane && first+j/R<n)f[first+j/R].meta[base+j%R]=z;
    }
}
__global__ void mix_scale(Frame* f){
    auto a=f+blockIdx.x;
    float v=0;
    auto input=(const U*)a->h;
    for(int j=threadIdx.x;j<20480;j+=256){
        float z=widen(input[j]);
        v+=z*z;
    }
    float q=total<256>(v);
    if(!threadIdx.x)a->raw[0]=1.f/sqrtf(q/20480.f+1e-20f);
}
template<int T,int R> static void run_mix(Prompt p,Link l,Stream s){
    mix_tile<T,R><<<dim3(24/R,(p.n+T-1)/T),256,0,s>>>(p.f,l,p.n);
    mix_scale<<<p.n,256,0,s>>>(p.f);
}
// Pack rows with an odd number of cache lines. No arithmetic on the activations.
__global__ void pack_4096(const U* x,int pitch,U* padded,int stride){
    int i=threadIdx.x+blockIdx.x*256;
    using Vec=U __attribute__((ext_vector_type(8)));
    auto p=reinterpret_cast<const Vec*>(x+blockIdx.y*pitch);
    auto q=reinterpret_cast<Vec*>(padded+blockIdx.y*stride);
    q[i]=p[i];
}

// Reuse every router weight across R rows and each activation across E columns.
// The 160 FMAs per lane and the wave sum are unchanged.
template<int R,int E> __global__ void route_tile(const U* x,float* score,const U* w,int count){
    int e=(blockIdx.x*4+threadIdx.x/32)*E,lane=threadIdx.x&31;
    int t=blockIdx.y*R;
    float acc[R][E]{};
    int row[R];
    #pragma unroll
    for(int i=0;i<R;i++)row[i]=min(t+i,count-1);
    #pragma unroll 4
    for(int k=lane;k<5120;k+=32){
        float a[R],b[E];
        #pragma unroll
        for(int i=0;i<R;i++)a[i]=widen(x[row[i]*5120+k]);
        #pragma unroll
        for(int j=0;j<E;j++)b[j]=widen(w[(e+j)*5120+k]);
        #pragma unroll
        for(int i=0;i<R;i++)
            #pragma unroll
            for(int j=0;j<E;j++)acc[i][j]=fmaf(b[j],a[i],acc[i][j]);
    }
    #pragma unroll
    for(int i=0;i<R;i++)
        #pragma unroll
        for(int j=0;j<E;j++){
            float value=sum(acc[i][j]);
            if(!lane && t+i<count)score[(t+i)*384+e+j]=value;
        }
}
template<int R,int E> static void launch_router(Prompt p,const Layer& l,Stream s){
    route_tile<R,E><<<dim3(96/E,(p.n+R-1)/R),128,0,s>>>(p.x,p.score,l.router_bf,p.n);
}
