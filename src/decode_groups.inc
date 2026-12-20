// A rank has four independent 4096 -> 1024 output projections.
// Schedule their rows together without changing the reduction order.
struct OutputGroups {Quant w[4];};
template<int bits> __global__ void output_groups(OutputGroups g,State* a){
    int row=blockIdx.x*4+threadIdx.x/32,group=blockIdx.y;
    float v=dot<bits>(g.w[group],a->qb+group*4096,row);
    if(!(threadIdx.x&31))a->oa[group*1024+row]=narrow(v);
}
static void output_a(const Layer& l,State* a,Stream s,bool fused){
    int bits=l.oa[0].bits;
    if(fused && (bits==5 || bits==6 || bits==mx8) && bits==l.oa[1].bits && bits==l.oa[2].bits && bits==l.oa[3].bits){
        OutputGroups g{{l.oa[0],l.oa[1],l.oa[2],l.oa[3]}};
        if(bits==mx8)output_groups<mx8><<<dim3(256,4),128,0,s>>>(g,a);
        else if(bits==6)output_groups<6><<<dim3(256,4),128,0,s>>>(g,a);
        else output_groups<5><<<dim3(256,4),128,0,s>>>(g,a);
    }else for(int i=0;i<4;i++)linear(l.oa[i],a->qb+i*4096,a->oa+i*1024,s);
}
template<int bits> __global__ void inputs(Quant qa,Quant kv,State* a){
    int row=blockIdx.x*4+threadIdx.x/32;
    bool is_key=row>=1280;
    int i=is_key?row-1280:row;
    float value=dot<bits>(is_key?kv:qa,a->x,i);
    if(!(threadIdx.x&31))(is_key?a->key:a->qr)[i]=narrow(value);
}
template<int bits> __global__ void mixed_inputs(Quant qa,Quant kv,State* a,Link link){
    if(blockIdx.x<50){link_waves(a,link);return;}
    int row=(blockIdx.x-50)*4+threadIdx.x/32;
    bool is_key=row>=1280;
    int i=is_key?row-1280:row;
    float value=dot<bits>(is_key?kv:qa,a->x,i);
    if(!(threadIdx.x&31))(is_key?a->key:a->qr)[i]=narrow(value);
}
template<bool mixed=false> __global__ void dual_norm(State* a,const float* qscale,const float* kscale,Link link){
    if constexpr(mixed)if(blockIdx.x==2){
        if(threadIdx.x<32)balance_lane<true>(a,link);
        return;
    }
    U* x=blockIdx.x?a->key:a->qr;
    const float* w=blockIdx.x?kscale:qscale;
    int n=blockIdx.x?512:1280;
    float sq=0;
    for(int i=threadIdx.x;i<n;i+=256){float z=widen(x[i]);sq+=z*z;}
    float inv=1.f/sqrtf(total<256>(sq)/float(n)+1e-20f);
    for(int i=threadIdx.x;i<n;i+=256)x[i]=narrow(widen(x[i])*inv*w[i]);
}
#include "query_grid.inc"
static void input_projection(const Layer& l,State* a,Stream s,bool fused,bool mixed,int pos,int extra){
    if(mixed){
        if(l.qa.bits==mx8)mixed_inputs<mx8><<<498,128,0,s>>>(l.qa,l.kv,a,l.attn);
        else if(l.qa.bits==6)mixed_inputs<6><<<498,128,0,s>>>(l.qa,l.kv,a,l.attn);
        else mixed_inputs<5><<<498,128,0,s>>>(l.qa,l.kv,a,l.attn);
        dual_norm<true><<<3,256,0,s>>>(a,l.qr_norm,l.kv_norm,l.attn);
    }else if(fused && l.qa.bits==l.kv.bits && (l.qa.bits==5 || l.qa.bits==6)){
        if(l.qa.bits==6)inputs<6><<<448,128,0,s>>>(l.qa,l.kv,a);
        else inputs<5><<<448,128,0,s>>>(l.qa,l.kv,a);
        dual_norm<<<2,256,0,s>>>(a,l.qr_norm,l.kv_norm,Link{});
    }else{
        linear(l.qa,a->x,a->qr,s);
        rms<1280><<<1,256,0,s>>>(a->qr,l.qr_norm);
        linear(l.kv,a->x,a->key,s);
        rms<512><<<1,256,0,s>>>(a->key,l.kv_norm);
    }
    if(extra==2)fused_projection<true>(l,a,s,pos);
    else if(extra==1)fused_projection<false>(l,a,s,pos);
    else linear(l.qb,a->qr,a->qb,s);
}

