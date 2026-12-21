// This scratch belongs to the second rank. Estimate the incoming
// residual using the shared expert while both CPU teams are occupied.
// None of these kernels may write a verified state or a KV history.
__global__ void estimate_residual(const State* src,State* dst){
    int k=blockIdx.x*128+threadIdx.x;
    src+=blockIdx.y;dst+=blockIdx.y;
    float y=widen(src->shared[k]);
    float h[4];
    for(int i=0;i<4;i++)h[i]=widen(src->h[i][k]);
    for(int j=0;j<4;j++){
        float v=0;
        for(int i=0;i<4;i++)v+=src->comb[4*i+j]*h[i];
        dst->h[j][k]=narrow(v+src->post[j]*y);
    }
}
__global__ void estimate_links(State* a,ds::Link link){
    ds::link_waves(a+blockIdx.y,link);
}
__global__ void estimate_input(State* a){
    int k=blockIdx.x*128+threadIdx.x;
    a+=blockIdx.y;
    float h[4],sum=0;
    for(int i=0;i<4;i++)h[i]=widen(a->h[i][k]);
    for(int j=0;j<4;j++){
        float v=0;
        for(int i=0;i<4;i++)v+=a->comb[4*i+j]*h[i];
        sum+=a->pre[j]*v;
    }
    a->work.x[k]=narrow(sum);
}
__global__ void estimate_norm(State* a,const float* norm){
    U* x=a[blockIdx.x].work.x;
    int i=threadIdx.x;
    float v[20],sq=0;
    #pragma unroll
    for(int j=0;j<20;j++){v[j]=widen(x[i+j*256]);sq+=v[j]*v[j];}
    float inv=rsqrtf(ds::total<256>(sq)/5120.f+1e-20f);
    #pragma unroll
    for(int j=0;j<20;j++)x[i+j*256]=narrow(v[j]*inv*norm[i+j*256]);
}
__global__ void estimate_scores(const State* a,const float* bias,float* scores){
    int i=threadIdx.x,t=blockIdx.x;
    float z=a[t].score[i];
    scores[t*384+i]=sqrtf(z>20.f?z:log1pf(expf(z)))+bias[i];
}
void estimate_experts(const State* a,State* tmp,int n,const ds::Layer& next,float* scores,Stream s){
    if(n<2 || n>4 || next.router_mode!=3)throw std::runtime_error("expert hint configuration");
    estimate_residual<<<dim3(40,n),128,0,s>>>(a,tmp);
    estimate_links<<<dim3(50,n),128,0,s>>>(tmp,next.attn);
    ds::balance<true><<<dim3(1,n),32,0,s>>>(tmp,next.attn);
    estimate_input<<<dim3(40,n),128,0,s>>>(tmp);
    estimate_norm<<<n,256,0,s>>>(tmp,next.ffn.norm);
    if(n==3)router_fixed<3,20,1><<<384,32,0,s>>>(tmp,next.router_bf);
    else fixed_router<16>(tmp,next.router_bf,n,s);
    estimate_scores<<<n,384,0,s>>>(tmp,next.correction,scores);
}
