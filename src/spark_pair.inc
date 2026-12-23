// Batched proposals for a pair of requests, inspired by wanga10000's
// WANGA_SPEED_5. The two five-row drafts attend to separate histories.
// The final stage can skip expert outputs the verifier cannot use.
template<int K> static void both_matrices(const U* w,const U* src,U* dst,int n,Stream s,
                                        int parts=1,int in=stride,int out=stride){
    packed_dense<K,2*N><<<dim3(n/4,parts),128,0,s>>>(w,src,dst,in,out,n,-1);
}
void twin_attention(Device d,int layer,History left,History right,Stream s){
    constexpr int M=2*N;
    const auto& l=d.l[layer];
    State* a=d.a;
    verify::prepare_head<<<M,256,0,s>>>(a,l.attn.norm);
    draft_links_and_inputs<M><<<50+(1280+512)/4,128,0,s>>>(a,l.attn,l.qa,l.kv);
    verify::normalization<<<dim3(3,M),256,0,s>>>(a,l.qr_norm,l.kv_norm,l.attn);
    both_matrices<1280>(l.qb,a->qr,d.query,16384,s,1,stride,16384);
    for(int j=0;j<2;j++){
        const auto& side=j?right:left;
        U* p=side.keys[layer];
        rotate_keys<<<N,512,0,s>>>(a[j*N].key,p,side.at,stride,true);
        ds::attend<1,true><<<dim3(32,N),256,0,s>>>(d.query+j*N*16384,l.sink,p,p+128*512,
            nullptr,side.at,0,-1,nullptr,side.at);
    }
    both_matrices<4096>(l.oa,d.query,a->oa,1024,s,4,16384,stride);
    both_matrices<4096>(l.ob,a->oa,a->a,H,s);
}
// Number the expert destinations in the original ten-row layout.
// Skip the tail of both contexts, but pack the grid itself densely.
// A pair shares the immutable expert, never its accumulators.
__global__ void twin_mapping(State* a,int span){
    static_assert(6*N<=31); // five bits per destination, zero is unused
    int c=threadIdx.x;
    if(c>=2*span)return;
    int i=c+(c>=span?3*N-span:0);
    int key=a[i/3].work.route.id[i%3];
    int earlier=0,partner=0;
    #pragma unroll
    for(int t=0;t<6*N;t++){
        if(t%(3*N)>=span || key!=a[t/3].work.route.id[t%3])continue;
        earlier+=t<i;
        if(t>i && !partner)partner=t+1;
    }
    a->raw[c]=float(earlier%2?0:((i+1)|(partner<<5)));
}
template<int K> __global__ void twin_matvec(State* a,const B* w,const float* table){
    int pair=int(a->raw[blockIdx.y]);
    if(!pair)return;
    if(pair>=32)draft_group<K,2,5>(a,w,table,pair);
    else draft_group<K,1,5>(a,w,table,pair);
}
__global__ void twin_mix(State* a,int span){
    int row=blockIdx.y;
    a+=row+(row>=span?N-span:0);
    int k=blockIdx.x*256+threadIdx.x;
    float v=0;
    for(int j=0;j<3;j++)v=fmaf(a->work.route.weights[j],widen(a->gpu[j][k]),v);
    a->ffn[k]=narrow(widen(narrow(v))+widen(a->shared[k]));
}
void twin_ffn(Device d,const State* peer,int layer,int need,Stream s){
    constexpr int M=2*N;
    const auto& l=d.l[layer];
    State* a=d.a;
    verify::join_rows<false><<<dim3(20,M),256,0,s>>>(a,peer);
    ff_input<<<M,256,0,s>>>(a,l.ffn.norm);
    draft_links_and_scores<M><<<50+32*M,128,0,s>>>(a,l.ffn,l.router);
    draft_balance_and_rank<<<dim3(2,M),128,0,s>>>(a,l.ffn,l.bias);
    both_matrices<H>(l.gu,a->work.x,a->gated,2*F,s);
    shared_act<<<dim3(F/128,M),128,0,s>>>(a,d.table);
    both_matrices<F>(l.down,a->inner,a->shared,H,s);
    constexpr int g=draft_waves*gates_per_wave,h=draft_waves*outputs_per_wave;
    twin_mapping<<<1,32,0,s>>>(a,3*need);
    twin_matvec<H><<<dim3(F/g,6*need),32*draft_waves,0,s>>>(a,l.weights,d.table);
    twin_matvec<F><<<dim3(H/h,6*need),32*draft_waves,0,s>>>(a,l.weights,d.table);
    twin_mix<<<dim3(20,2*need),256,0,s>>>(a,need);
}
// Leave both peers' ffn vectors in place. Normalize h directly into
// contiguous x rows, a separate field that no peer is still reading.
__global__ void twin_finish(State* a,const State* peer,int span){
    int j=blockIdx.y;
    int src=j+(j>=span?N-span:0);
    ds::residual_body(a+src,peer[src].ffn,a[src].ffn);
}
__global__ void twin_norm(State* a,const float* weights,int span){
    int j=blockIdx.x;
    ds::collapse_norm_body(a+j+(j>=span?N-span:0),a[j].x,weights);
}
void twin_head(Device d,const State* peer,ds::Quant q,int n,Stream s){
    twin_finish<<<dim3(20,2*n),256,0,s>>>(d.a,peer,n);
    twin_norm<<<2*n,256,0,s>>>(d.a,d.outnorm,n);
    verify::parallel_linear(d.a,2*n,&q,offsetof(State,x),0,s,1,true);
}
void twin_paths(Device d,const State* peer,int first,int second,int n,Stream s,float cut){
    select_path<peak_blocks,128>(d,peer,first,s,cut,n);
    d.a+=n;d.scores+=n*V;d.path+=n;d.margin+=n;
    select_path<peak_blocks,128>(d,peer+n,second,s,cut,n);
}
