#include "matrix_attention.inc"
// Matrix-major prompt processing. Reuse the same residual, router, and
// attention math as one-token generation; only complete groups enter KV.
__global__ void start_prompt(Frame* f,const U* input){
    int j=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    #pragma unroll
    for(int i=0;i<4;i++)f[t].h[i][j]=input[5120*t+j];
    if(j<4)f[t].pre[j]=j==0;
}
void prompt_begin(Prompt p,Stream s){
    start_prompt<<<dim3(20,p.n),256,0,s>>>(p.f,p.x);
}
template<int bits> __global__ void expand_dense(Quant w,U* out,int first,int count,int pad=0){
    int i=(blockIdx.x*256+threadIdx.x)*8;
    if(i>=count)return;
    int j=i+first;
    out+=(i>>12)*pad;
    float scale,offset=0;
    if constexpr(bits==8)scale=half_value(w.base[j/32]);
    if constexpr(bits==6)scale=half_value(w.base[j/256])*float((int8_t)w.sc[j/16]);
    if constexpr(bits==5){
        scale=half_value(w.base[j/256])*bits6(w.sc,j/32);
        offset=half_value(w.bias[j/256])*bits6(w.mn,j/32);
    }
    using Vec=U __attribute__((ext_vector_type(8)));
    Vec v;
    if constexpr(bits!=8)if(w.striped){
        int t=(j%256)/8,lane=(t&3)+((t&16)>>2),run=(t>>2)&3;
        const B* p=w.q+j/256*(32*bits);
        W a,b=0;
        __builtin_memcpy(&a,p+lane*16+run*4,4);
        __builtin_memcpy(&b,p+128+(lane*4+run)*(bits-4),bits-4);
        #pragma unroll
        for(int k=0;k<8;k++)v[k]=narrow(scale*extract_code<bits>(a,b,k)-offset);
        *reinterpret_cast<Vec*>(out+i)=v;
        return;
    }
    #pragma unroll
    for(int k=0;k<8;k++){
        int code;
        if constexpr(bits==8)code=(int8_t)w.q[j+k];
        if constexpr(bits==6)code=int(bits6(w.q,j+k)^32)-32;
        if constexpr(bits==5){
            int bit=(j+k)*5;
            W q=w.q[bit/8];
            if((k*5)%8>3)q|=W(w.q[bit/8+1])<<8;
            code=(q>>(bit%8))&31;
        }
        v[k]=narrow(scale*code-offset);
    }
    *reinterpret_cast<Vec*>(out+i)=v;
}
__global__ void check_values(const U* a,const U* b,int n,int* mismatch){
    int j=blockIdx.x*256+threadIdx.x;
    if(j<n && a[j]!=b[j])atomicExch(mismatch,1);
}
// Before allocating the cache, compare every participating prompt weight
// from both layouts. The caller supplies temporary space for 8M values.
void verify_stripe(Quant w,Stream s,B* copy,U* a,U* b,int* mismatch){
    constexpr int chunk=8*1024*1024;
    for(int start=0;start<w.width*w.rows;start+=chunk){
        int n=std::min(chunk,w.width*w.rows-start);
        int grid=(n+2047)/2048;
        Quant flat=w;
        flat.width=256;flat.rows=n/256;flat.q=copy;
        flat.base+=start/256;
        flat.sc+=(w.bits==6?start/16:start/32*3/4);
        if(w.bits==5){flat.mn+=start/32*3/4;flat.bias+=start/256;}
        auto status=hipMemcpyAsync(copy,w.q+start/8*w.bits,n/8*w.bits,hipMemcpyDeviceToDevice,s);
        if(status!=hipSuccess)throw std::runtime_error("stripe verification copy");
        stripe(flat,s,true);
        if(w.bits==6){
            expand_dense<6><<<grid,256,0,s>>>(w,a,start,n);
            expand_dense<6><<<grid,256,0,s>>>(flat,b,0,n);
        }else{
            expand_dense<5><<<grid,256,0,s>>>(w,a,start,n);
            expand_dense<5><<<grid,256,0,s>>>(flat,b,0,n);
        }
        check_values<<<(n+255)/256,256,0,s>>>(a,b,n,mismatch);
    }
}
void runpanel(const U*,const U*,U*,U*,U*,int,int,int,int,int,int,Stream);
static void grouped(Quant w,const U* x,U* out,U* work,int n,int xs,int ys,Stream s,U* scratch=nullptr){
    constexpr int capacity=32*1024*1024;
    constexpr int pad=64;
    int pd=w.width==4096?pad:0;
    int step=capacity/(w.width+pd)/128*128;
    for(int first=0;first<w.rows;first+=step){
        int count=w.rows-first<step?w.rows-first:step;
        int elems=count*w.width,grid=(elems+2047)/2048;
        // scratch may also contain x. Keep the first 6144*n elements
        // intact, followed by two disjoint, aligned packed operands.
        bool panel=scratch && n>=2048 && xs<=6144 && !(xs%16) && !(count%16)
                   && !((w.width+pd)%16) && count*(w.width+pd)<=n*(30720-13312);
        if(panel && w.bits==mx8 && !(w.width%128)){
            auto packed=scratch+13312*n;
            panel_mx8<<<dim3(w.width/128,count/16),256,0,s>>>(
                w,reinterpret_cast<NativeVec*>(packed),first);
            runpanel(x,nullptr,out+first,scratch+6144*n,packed,n,count,w.width,xs,ys,w.width,s);
            continue;
        }
        if(w.bits==mx8)expand_mx8<<<grid,256,0,s>>>(w,work,first*w.width,elems,pd);
        else if(w.bits==5)expand_dense<5><<<grid,256,0,s>>>(w,work,first*w.width,elems,pd);
        if(w.bits==6)expand_dense<6><<<grid,256,0,s>>>(w,work,first*w.width,elems,pd);
        if(w.bits==8)expand_dense<8><<<grid,256,0,s>>>(w,work,first*w.width,elems,pd);
        if(panel){
            runpanel(x,work,out+first,scratch+6144*n,scratch+13312*n,n,count,w.width,xs,ys,w.width+pd,s);
        }else matrix_product(x,work,out+first,n,count,w.width,n>=512?3:n>=64?1:0,s,xs,ys,w.width+pd);
    }
}
void prompt_dense(Quant w,const U* x,U* out,U* work,int n,Stream s,U* scratch){
    grouped(w,x,out,work,n,w.width,w.rows,s,scratch);
}
static void prompt_panels(Prompt p,Quant w,const U* x,U* out,Stream s){
    prompt_dense(w,x,out,p.weights,p.n,s,p.scratch);
}
static void connect_batch(Prompt p,Link l,Stream s){
    collapse<<<dim3(20,p.n),256,0,s>>>(p.f,p.x);
    rms<5120><<<p.n,256,0,s>>>(p.x,l.norm);
    run_mix<4,4>(p,l,s);
    balance<<<dim3(1,p.n),32,0,s>>>(p.f,l);
}
__global__ void window_batch(U* keys,U* ring,int start,int count,bool compressed){
    int j=threadIdx.x,t=blockIdx.x,pos=start+t;
    U* v=keys+t*512;
    float k=widen(narrow(rotated(v,j,pos,compressed)));
    __syncthreads();
    U packed=roundtrip<false>(k);
    v[j]=packed;
    if(t+128>=count)ring[(pos%128)*512+j]=packed;
}
__global__ void compact_pairs(const U* values,U* latent,float* pair,int n){
    int j=threadIdx.x,t=blockIdx.x;
    auto x=values+t*2048;
    if(2*t+1==n){
        pair[j]=widen(x[j]);pair[j+512]=widen(x[j+512]);return;
    }
    float gate=sigmoid(widen(x[j+512])-widen(x[j+1536]));
    latent[512*t+j]=narrow(gate*widen(x[j])+(1.f-gate)*widen(x[j+1024]));
}
__global__ void store_batch(const U* latent,U* out,int start,int ratio){
    int j=threadIdx.x,t=blockIdx.x;
    float v=widen(narrow(rotated(latent+512*t,j,start+t*ratio,true)));
    out[512*t+j]=roundtrip<true>(v);
}
__global__ void score_batch(Prompt p,const U* keys,int first,int ratio,int layer){
    int t=first+blockIdx.y,n=(p.start+t+1)/ratio;
    if(n<=512 || int(blockIdx.x)*8>=n)return;
    score_impl(p.temp+4096*t,p.scratch+32*t,p.keep+t*flash256::mask_words,p.idx[blockIdx.y].scores,keys,n,layer>20 && n>16384);
}
template<bool compact=false> __global__ void filter_batch(Prompt p,int first){
    int t=first+blockIdx.x,n=p.start+t+1;
    if(n<=16384)return;
    Index* idx=p.idx+blockIdx.x;
    int count=(n+7)/8;
    for(int i=threadIdx.x;i<count;i+=256){
        float v=-INFINITY;
        for(int j=i*8;j<min(n,i*8+8);j++)v=fmaxf(v,idx->scores[j]);
        idx->blocks[i]=i==count-1?INFINITY:v;
    }
    __syncthreads();
    select_body<!compact>(idx->blocks,count,2048,p.keep+t*flash256::mask_words);
}
// Reuse the block-score workspace after layer 20. Removing masked
// scores preserves ties by original position because the list is sorted.
// If the cutoff itself can include masked (-inf) entries, replay the
// full selector so even nonfinite inputs obey the original tie rule.
__global__ void select_survivors(Prompt p,int first){
    int t=first+blockIdx.x,n=p.start+t+1;
    auto* idx=p.idx+blockIdx.x;
    const int* kept=p.keep+t*flash256::mask_words;
    int* selected=p.selected+t*512;
    int count=surviving_rows(kept,n);
    select_body<false>(idx->blocks,count,512,selected);
    __syncthreads();
    int i=threadIdx.x;
    int a=selected[i],b=selected[i+256];
    bool edge=order(idx->blocks[a])<=order(-INFINITY) || order(idx->blocks[b])<=order(-INFINITY);
    if(__syncthreads_or(edge)){
        for(int j=i;j<n;j+=256)idx->scores[j]=-INFINITY;
        __syncthreads();
        for(int j=i;j<count;j+=256)idx->scores[unpack_position(kept,j)]=idx->blocks[j];
        __syncthreads();
        select_body<false>(idx->scores,n,512,selected);
    }else{
        selected[i]=unpack_position(kept,a);
        selected[i+256]=unpack_position(kept,b);
    }
}
__global__ void select_batch(Prompt p,int first,int ratio){
    int t=first+blockIdx.x,n=(p.start+t+1)/ratio;
    if(n>512)select_body<false>(p.idx[blockIdx.x].scores,n,512,p.selected+t*512);
}
static void compressed_batch(Prompt p,const Layer& l,int ratio,Stream s,int lo,int hi){
    const int k=p.n/ratio,base=p.start/ratio;
    if(l.compressor){
        matrix_product(p.x,l.compressor,ratio==2?p.scratch:p.temp,p.n,512*ratio,5120,2,s);
        if(ratio==2)compact_pairs<<<(p.n+1)/2,512,0,s>>>(p.scratch,p.temp,l.pair,p.n);
        if(k){
            rms<512><<<k,256,0,s>>>(p.temp,l.compress_norm);
            matrix_product(p.temp,l.ik,p.scratch,k,128,512,1,s);
            rms<128><<<k,256,0,s>>>(p.scratch,l.inorm);
            index_rotate<<<dim3(1,k),128,0,s>>>(p.scratch,l.keys+base*128,p.start,ratio);
            store_batch<<<k,512,0,s>>>(p.temp,l.compressed+base*512,p.start,ratio);
        }
    }
    if(!l.iq || base+k<=512)return;
    matrix_product(p.low,l.iq,p.temp,p.n,4096,1280,3,s);
    index_rotate<<<dim3(32,p.n),128,0,s>>>(p.temp,p.temp,p.start,1);
    matrix_product(p.x,l.iweights,p.scratch,p.n,32,5120,0,s);
    for(int first=lo;first<hi;first+=64){
        int num=hi-first<64?hi-first:64;
        int end=(p.start+first+num)/ratio;
        if(end<=512)continue;
        // Choose the compact layout for whole tiles only. The layer
        // writing the block list and all consumers use the same test.
        if((p.mode&1) && l.index>20 && p.start+first>=16384){
            score_matrix<false,true><<<dim3(128,num),128,0,s>>>(p,l.keys,first,ratio,l.index);
            select_survivors<<<num,256,0,s>>>(p,first);
            continue;
        }
        if(p.mode&1)score_matrix<<<dim3((end+127)/128,num),128,0,s>>>(p,l.keys,first,ratio,l.index);
        else score_batch<<<dim3((end+7)/8,num),256,0,s>>>(p,l.keys,first,ratio,l.index);
        if(l.index==20 && end>16384){
            if((p.mode&1) && p.start+first>=16384)filter_batch<true><<<num,256,0,s>>>(p,first);
            else filter_batch<<<num,256,0,s>>>(p,first);
        }
        select_batch<<<num,256,0,s>>>(p,first,ratio);
    }
}
// Before the attention projections the query buffer is free. Pack the
// inputs there and stream each native Engram weight panel directly
// into the 64 MiB expansion buffer. The output consumes all of scratch.
static void engram_panels(Prompt p,Quant w,Stream s){
    constexpr int width=6144,cols=25600;
    constexpr int step=(32*1024*1024)/width/256*256;
    static_assert((size_t(step)*width)<=32*1024*1024);
    static_assert(cols%256==0);
    if(w.width!=width || w.rows!=cols || w.bits!=mx8 || p.n<2048){
        prompt_dense(w,p.x,p.scratch,p.weights,p.n,s);
        return;
    }
    for(int first=0;first<cols;first+=step){
        int count=std::min(cols-first,step);
        panel_mx8<<<dim3(width/128,count/16),256,0,s>>>(w,reinterpret_cast<NativeVec*>(p.weights),first);
        runpanel(p.x,nullptr,p.scratch+first,p.query,p.weights,p.n,count,width,width,cols,width,s);
    }
}
void prompt_index(Prompt p,const Layer& l,Stream s,int lo,int hi){
    if(l.gate){
        engram_panels(p,l.ngram,s);
        engram_update<<<dim3(4,p.n),256,0,s>>>(p.f,l.gate,p.scratch);
    }
    connect_batch(p,l.attn,s);
    prompt_panels(p,l.qa,p.x,p.low,s);
    rms<1280><<<p.n,256,0,s>>>(p.low,l.qr_norm);
    prompt_panels(p,l.qb,p.low,p.query,s);
    int ratio=l.index<2?0:l.index<20?2:1;
    U* keys=p.window+128*512;
    // A reused prefix can stop at any even position. Rotate the previous
    // window into chronological order before any slot can be overwritten.
    if(p.start){
        int k=p.start&127;
        (void)hipMemcpyAsync(p.window,l.ring+k*512,(128-k)*512*sizeof(U),hipMemcpyDeviceToDevice,s);
        if(k)(void)hipMemcpyAsync(p.window+(128-k)*512,l.ring,k*512*sizeof(U),hipMemcpyDeviceToDevice,s);
    }
    prompt_panels(p,l.kv,p.x,keys,s);
    rms<512><<<p.n,256,0,s>>>(keys,l.kv_norm);
    window_batch<<<p.n,512,0,s>>>(keys,l.ring,p.start,p.n,ratio>0);
    if(ratio)compressed_batch(p,l,ratio,s,lo,hi);
}
void prompt_values(Prompt p,const Layer& l,Stream s){
    int ratio=l.index<2?0:l.index<20?2:1;
    if((p.mode&2) && p.n>=2)matrix_attention(p,l,ratio,s);
    else attend<0><<<dim3(32,p.n),256,0,s>>>(p.query,l.sink,p.window,l.compressed,p.selected,p.start,ratio,p.start);
    // The two output projections both have width 4096. Offset each
    // successive row by another 128 bytes to avoid cache conflicts.
    constexpr int stride=4096+64;
    for(int i=0;i<4;i++){
        U* x=p.query+i*4096;
        pack_4096<<<dim3(2,p.n),256,0,s>>>(x,16384,p.scratch,stride);
        grouped(l.oa[i],p.scratch,p.temp+i*1024,p.weights,p.n,stride,4096,s,p.scratch);
    }
    pack_4096<<<dim3(2,p.n),256,0,s>>>(p.temp,4096,p.scratch,stride);
    grouped(l.ob,p.scratch,p.partial,p.weights,p.n,stride,5120,s,p.scratch);
}
__global__ void choose_image(Prompt p,const float* text,const float* vision,const B* mask){
    int t=blockIdx.x;
    choose_body<true>(p.score+t*384,p.route+t,mask[t]?vision:text,p.x,nullptr);
}
void vision_route(Prompt p,const Layer& l,Stream s,const float* bias,const B* mask){
    residual<<<dim3(20,p.n),256,0,s>>>(p.f,p.peer,p.partial);
    connect_batch(p,l.ffn,s);
    launch_router<8,4>(p,l,s);
    choose_image<<<p.n,384,0,s>>>(p,l.correction,bias,mask);
}
void prompt_route(Prompt p,const Layer& l,Stream s){
    residual<<<dim3(20,p.n),256,0,s>>>(p.f,p.peer,p.partial);
    connect_batch(p,l.ffn,s);
    if(l.router_bf && (p.mode&4)){
        launch_router<8,4>(p,l,s);
        choose<true><<<p.n,384,0,s>>>(p.score,p.route,l.correction,p.x,nullptr);
    }else route_kernel(p.x,p.score,p.route,p.n,l.router,l.correction,nullptr,p.mode>>2,s,l.router_bf,l.router_mode);
}

#include "batch_moe.inc"
