#pragma once
// Grouped verification. Link partials use one workgroup per original
// position. The remaining workgroups expand one matrix row for N inputs.
namespace verify {
// The first fifty blocks along x produce the unmodified link sums.
// The rest share one activation read across two or four output rows.
// Both qa and kv start at row multiples of the selected tile size.
template<int N,int bits,int R,int Roll,bool gate,bool compact>
__global__ void tiled_link(State* __restrict__ a,Quant w,Quant k,ds::Link link){
    if(blockIdx.x<50){ds::link_waves(a+blockIdx.y,link);return;}
    int lane=threadIdx.x&31;
    int first=(((blockIdx.x-50)*N+blockIdx.y)*4+threadIdx.x/32)*R;
    int from=gate?offsetof(State,work)+offsetof(ds::Post,x):offsetof(State,x);
    int to=gate?offsetof(State,gated):offsetof(State,qr);
    if constexpr(gate){
        if(first>=w.rows)return;
    }else{
        if(first>=1792)return;
        if(first>=1280){w=k;first-=1280;to=offsetof(State,key);}
    }
    constexpr int width=5120;
#include "row_tile.inc"
}
template<int N,int R,int Roll,bool vector>
__global__ void tiled_byte(State* __restrict__ a,Quant w,ds::Link link){
    if(blockIdx.x<50){ds::link_waves(a+blockIdx.y,link);return;}
    int first=(((blockIdx.x-50)*N+blockIdx.y)*4+threadIdx.x/32)*R;
    if(first>=w.rows)return;
    int lane=threadIdx.x&31;
    using Group=U __attribute__((ext_vector_type(8)));
    using Codes=W __attribute__((ext_vector_type(2)));
    using Pack=W __attribute__((ext_vector_type(4)));
    float sums[R][N]={};
    #pragma unroll 1
    for(int j=lane*32;j<5120;j+=1024){
        float scales[R];Pack bytes[R][2];
        #pragma unroll
        for(int r=0;r<R;r++){
            int off=(first+r)*5120+j;
            scales[r]=ds::half_value(w.base[off/32]);
            if constexpr(vector)__builtin_memcpy(bytes[r],w.q+off,32);
        }
        #pragma unroll Roll
        for(int g=0;g<4;g++){
            Group vals[N];
            #pragma unroll
            for(int t=0;t<N;t++)__builtin_memcpy(&vals[t],a[t].work.x+j+g*8,16);
            #pragma unroll
            for(int r=0;r<R;r++){
                Codes x;
                if constexpr(vector){
                    x[0]=bytes[r][g/2][(g%2)*2];x[1]=bytes[r][g/2][(g%2)*2+1];
                }else __builtin_memcpy(&x,w.q+(first+r)*5120+j+g*8,8);
                #pragma unroll
                for(int i=0;i<8;i++){
                    float v=scales[r]*float(int8_t(x[i/4]>>(8*(i%4))));
                    #pragma unroll
                    for(int t=0;t<N;t++)sums[r][t]+=v*widen(vals[t][i]);
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<N;t++){
            float v=ds::sum(sums[r][t]);
            if(!lane)a[t].gated[first+r]=narrow(v);
        }
    }
}

// Preserve each dot product's scalar order while sharing one decoded
// MXFP8 weight stream across all active verification positions.
struct LinkMatrix {const B *code,*scale;};
template<int N,bool gate>
__global__ void native_links(State* __restrict__ a,LinkMatrix data,LinkMatrix kv,const float* fn){
    // Each of the first 50 workgroups handles one part of the link
    // for the whole batch, reading each FP32 coefficient just once.
    if(blockIdx.x<50){
        ds::Link link{};
        link.fn=fn;
        ds::link_waves<8,N>(a,link);
        return;
    }
    int r=(blockIdx.x-50)*4+threadIdx.x/32;
    int lane=threadIdx.x&31;
    unsigned from=gate?offsetof(State,work)+offsetof(ds::Post,x):offsetof(State,x);
    unsigned to=gate?offsetof(State,gated):offsetof(State,qr);
    if constexpr(!gate){
        if(r>=1280){data=kv;r-=1280;to=offsetof(State,key);}
    }
    Quant w{5120,0,ds::mx8,data.code,data.scale,nullptr,nullptr,nullptr};
    float sums[N]={};
    #pragma unroll 4
    for(int col=lane*8;col<5120;col+=256){
        float v[8];
        ds::native_coefficients<ds::mx8,true>(w,r,col,v);
        accumulate<N,true>(sums,a,from,col,v);
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        auto dest=reinterpret_cast<U*>(reinterpret_cast<B*>(a+t)+to);
        float value=ds::sum(sums[t]);
        if(!lane)dest[r]=narrow(value);
    }
}

template<int N> void dispatch_tile(State* a,int part,const ds::Layer& l,Stream s){
    if(part==0 && l.qa.bits==ds::mx8){
        native_links<N,false><<<50+448,128,0,s>>>(a,{l.qa.q,l.qa.sc},{l.kv.q,l.kv.sc},l.attn.fn);
    }else if(part==1 && l.gu.bits==ds::mx8){
        if(l.gu.rows%4)throw std::runtime_error("shared gate extent");
        native_links<N,true><<<50+l.gu.rows/4,128,0,s>>>(a,{l.gu.q,l.gu.sc},{},l.ffn.fn);
    }else if(part==0){
        constexpr int r=N==4?2:4;
        dim3 g(50+(1792/(4*r)+N-1)/N,N);
        if(l.qa.bits==5)tiled_link<N,5,r,1,false,true><<<g,128,0,s>>>(a,l.qa,l.kv,l.attn);
        else tiled_link<N,6,r,N==2?2:1,false,N!=4><<<g,128,0,s>>>(a,l.qa,l.kv,l.attn);
    }else if(part==1 && l.gu.bits==6){
        constexpr int r=N==2?4:2;
        dim3 g(50+(l.gu.rows/(4*r)+N-1)/N,N);
        if constexpr(N==3){
            if(l.shared_width==1024)tiled_link<N,6,r,2,true,false><<<g,128,0,s>>>(a,l.gu,{},l.ffn);
            else tiled_link<N,6,r,1,true,false><<<g,128,0,s>>>(a,l.gu,{},l.ffn);
        }else tiled_link<N,6,r,N==2?2:1,true,true><<<g,128,0,s>>>(a,l.gu,{},l.ffn);
    }else if(part==1 && l.gu.bits==8){
        dim3 g(50+(l.gu.rows/8+N-1)/N,N);
        if constexpr(N==2)tiled_byte<N,2,4,false><<<g,128,0,s>>>(a,l.gu,l.ffn);
        else if(l.shared_width==1024)tiled_byte<N,2,4,true><<<g,128,0,s>>>(a,l.gu,l.ffn);
        else tiled_byte<N,2,2,false><<<g,128,0,s>>>(a,l.gu,l.ffn);
    }else throw std::runtime_error("unsupported link tile");
}

template<int N,int Roll>
__device__ __forceinline__ void byte_gate(State* a,Quant w,int r){
    int lane=threadIdx.x%32;
    float sums[N]={};
    #pragma unroll 1
    for(int t=lane*32;t<5120;t+=1024){
        int off=r*5120+t;
        float d=ds::half_value(w.base[off/32]);
        #pragma unroll Roll
        for(int g=0;g<4;g++){
            float coefs[8];
            #pragma unroll
            for(int i=0;i<8;i++)coefs[i]=d*float((int8_t)w.q[off+g*8+i]);
            accumulate<N>(sums,a,offsetof(State,work)+offsetof(ds::Post,x),t+g*8,coefs);
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float x=ds::sum(sums[t]);
        if(!lane)a[t].gated[r]=narrow(x);
    }
}
template<int N,int bits,int Roll,bool gate>
__global__ void link_rows(State* __restrict__ a,Quant w,Quant k,ds::Link link){
    if(blockIdx.x<50){ds::link_waves(a+blockIdx.y,link);return;}
    int row=((blockIdx.x-50)*N+blockIdx.y)*4+threadIdx.x/32;
    if constexpr(gate){
        if(row>=w.rows)return;
        if constexpr(bits==8)byte_gate<N,Roll>(a,w,row);
        else known_row<N,6,5120,Roll>(a,w,row,offsetof(State,work)+offsetof(ds::Post,x),offsetof(State,gated));
    }else{
        if(row>=1792)return;
        bool key=row>=1280;
        known_row<N,bits,5120,Roll>(a,key?k:w,key?row-1280:row,
              offsetof(State,x),key?offsetof(State,key):offsetof(State,qr));
    }
}
template<int N,int Roll> void link_batch(State* a,int part,const ds::Layer& l,Stream s){
    if(part==0){
        dim3 grid(50+(448+N-1)/N,N);
        if(l.qa.bits==6)link_rows<N,6,Roll,false><<<grid,128,0,s>>>(a,l.qa,l.kv,l.attn);
        else link_rows<N,5,Roll,false><<<grid,128,0,s>>>(a,l.qa,l.kv,l.attn);
    }else if(part==1){
        dim3 grid(50+(l.gu.rows/4+N-1)/N,N);
        if(l.gu.bits==6)link_rows<N,6,Roll,true><<<grid,128,0,s>>>(a,l.gu,{},l.ffn);
        else link_rows<N,8,Roll,true><<<grid,128,0,s>>>(a,l.gu,{},l.ffn);
    }else{
        ds::OutputGroups g{};
        g.w[0]=l.ngram;
        known<N,6,6144,Roll><<<6400,128,0,s>>>(a,g,offsetof(State,ngram),offsetof(State,kvtable),25600);
    }
}
template<int N> void link_select(State* a,int part,const ds::Layer& l,int mode,Stream s){
    if(mode==4)dispatch_tile<N>(a,part,l,s);
    else if(mode==1)link_batch<N,1>(a,part,l,s);
    else if(mode==2)link_batch<N,2>(a,part,l,s);
    else if(mode==3)link_batch<N,4>(a,part,l,s);
    else throw std::runtime_error("unknown link mode");
}
void link_trial(State* a,int n,int part,const ds::Layer& l,int mode,Stream s){
    if(mode && ((part==0 && l.qa.bits==ds::mx8) || (part==1 && l.gu.bits==ds::mx8)))mode=4;
    if(part==2 && l.ngram.bits==ds::mx8)
        return parallel_linear(a,n,&l.ngram,offsetof(State,ngram),offsetof(State,kvtable),s,1,false);
    if(!mode){
        if(part==0)links_and_inputs<<<dim3(498,n),128,0,s>>>(a,l.qa,l.kv,l.attn);
        else if(part==1)linked_gate<<<dim3(50+l.gu.rows/4,n),128,0,s>>>(a,l.gu,l.ffn);
        else for(int t=0;t<n;t++)ds::linear(l.ngram,a[t].ngram,a[t].kvtable,s);
    }else if(n==2)link_select<2>(a,part,l,mode,s);
    else if(n==3)link_select<3>(a,part,l,mode,s);
    else if(n==4)link_select<4>(a,part,l,mode,s);
    else throw std::runtime_error("unsupported link batch");
}
}
