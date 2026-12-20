// Rows of the query up-projection are independent of the window key,
// the compression linear map, and the two index projections. They share
// normalized inputs but write to disjoint outputs. One launch lets the
// last workgroups of one task run alongside the start of the next.
struct AuxProjections {
    U* ring;
    int position,ratio,compress;
    const U *compressor,*query,*weights;
    Index* idx;
};
template<int width> __device__ __forceinline__
void aux_linear(int row,const U* w,const U* x,U* dst,float* raw){
    int lane=threadIdx.x&31;
    float v=0;
    for(int i=lane;i<width;i+=32)v+=widen(x[i])*widen(w[row*width+i]);
    float value=sum(v);
    if(!lane){
        if(raw)raw[row]=value;
        else dst[row]=narrow(value);
    }
}
template<int bits,bool indexed> __global__ void query_grid(State* a,Quant qb,AuxProjections aux){
    int group=blockIdx.x;
    if(group<4096){
        int row=group*4+threadIdx.x/32;
        float v=dot<bits>(qb,a->qr,row);
        if(!(threadIdx.x&31))a->qb[row]=narrow(v);
        return;
    }
    group-=4096;
    if(group<4){
        int j=128*group+threadIdx.x;
        float k=widen(narrow(rotated(a->key,j,aux.position,aux.ratio!=0)));
        aux.ring[512*(aux.position%128)+j]=roundtrip<false>(k);
        return;
    }
    group-=4;
    if(group<aux.compress){
        aux_linear<5120>(4*group+threadIdx.x/32,aux.compressor,a->x,nullptr,a->raw);
    }else if constexpr(indexed){
        group-=aux.compress;
        if(group<1024)aux_linear<1280>(4*group+threadIdx.x/32,aux.query,a->qr,aux.idx->q,nullptr);
        else aux_linear<5120>(4*(group-1024)+threadIdx.x/32,aux.weights,a->x,aux.idx->weight,nullptr);
    }
}
template<bool indexed>
static void fused_projection(const Layer& l,State* a,Stream s,int pos){
    int ratio=l.index<2?0:l.index<20?2:1;
    int comp=l.compressor?128*ratio:0;
    AuxProjections aux{l.ring,pos,ratio,comp,l.compressor,l.iq,l.iweights,l.idx};
    int groups=4100+comp+(indexed?1032:0);
    if(l.qb.bits==mx8)query_grid<mx8,indexed><<<groups,128,0,s>>>(a,l.qb,aux);
    else if(l.qb.bits==6)query_grid<6,indexed><<<groups,128,0,s>>>(a,l.qb,aux);
    else if(l.qb.bits==5)query_grid<5,indexed><<<groups,128,0,s>>>(a,l.qb,aux);
    else query_grid<8,indexed><<<groups,128,0,s>>>(a,l.qb,aux);
}

