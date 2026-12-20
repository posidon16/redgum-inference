
template<int N,int R,int Roll,bool straight,bool denseScales>
__global__ void head_rows(State* __restrict__ a,Quant w){
    constexpr int K=5120;
    int lane=threadIdx.x%32,first=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*R;
    unsigned chunk=lane/8,sub=lane%8;
    using Bytes=W __attribute__((ext_vector_type(4)));
    using Tail=U __attribute__((ext_vector_type(4)));
    using X=U __attribute__((ext_vector_type(8)));
    float acc[R][N]={};
    #pragma unroll 1
    for(int block=chunk;block<K/256;block+=4){
        Bytes lo[R];Tail hi[R];float ds0[R];W pair[R]{};
        #pragma unroll
        for(int row=0;row<R;row++){
            int id=(first+row)*(K/256)+block;
            const B* p=w.q+id*192;
            __builtin_memcpy(&lo[row],p+sub*16,16);
            __builtin_memcpy(&hi[row],p+128+sub*8,8);
            ds0[row]=ds::half_value(w.base[id]);
            if constexpr(denseScales){
                auto sc=w.sc+id*16+2*(sub&4);
                U v0,v1;
                v0=U(sc[(sub&3)/2]) | (U(sc[(sub&3)/2+2])<<8);
                v1=U(sc[(sub&3)/2+4]) | (U(sc[(sub&3)/2+6])<<8);
                pair[row]=v0|(W(v1)<<16);
            }
        }
        #pragma unroll Roll
        for(int g=0;g<4;g++){
            unsigned col=(lane&4)*32+32*g+8*(lane&3);
            X values[N];
            #pragma unroll
            for(int t=0;t<N;t++)__builtin_memcpy(&values[t],a[t].x+block*256+col,16);
            #pragma unroll
            for(int row=0;row<R;row++){
                int id=(first+row)*(K/256)+block;
                int8_t sc=denseScales?int8_t(pair[row]>>(g*8)):int8_t(w.sc[id*16+col/16]);
                float scale=ds0[row]*float(sc);
                W x=lo[row][g],y=hi[row][g];
                #pragma unroll
                for(int j=0;j<8;j++){
                    W bits=j<4?x:(x>>24)|(y<<8);
                    int code=straight?int(bits<<(26-(j&3)*6))>>26:ds::extract_code<6>(x,y,j);
                    float q=scale*float(code);
                    #pragma unroll
                    for(int t=0;t<N;t++)acc[row][t]+=q*widen(values[t][j]);
                }
            }
        }
    }
    #pragma unroll
    for(int row=0;row<R;row++){
        #pragma unroll
        for(int t=0;t<N;t++){
            float v=ds::sum(acc[row][t]);
            if(!lane)a[t].logits[first+row]=v;
        }
    }
}
// Multiple independent output rows share the activation vector read.
// Preserve the lane and summation order used by verify::reused.
template<int N,int bits,int R,int Roll,bool compact=true>
__global__ void multirow(State* __restrict__ a,ds::OutputGroups m,unsigned from,unsigned to){
    int lane=threadIdx.x&31,first=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*R;
    int group=blockIdx.y;
    Quant w=m.w[group];
    static_assert(bits==5 || bits==6);
    int width=w.width;
    from+=group*width*sizeof(U);
    to+=group*w.rows*sizeof(U);
#include "row_tile.inc"
}
// A 1280-column dot product uses 4 blocks across 32 lanes, then a
// fifth 256-column block. Share that last wave across 4 output rows.
// Transfer accumulator bits before and after the last 32 products,
// leaving the original reduction order and inactive outputs intact.

template<int N,int bits,int R,int Roll,bool compact>
__device__ __forceinline__ void portion(State* __restrict__ a,Quant w,unsigned from,int first,int block,int lane,float (&acc)[R][N]){
    constexpr int width=1280;
    using Bytes=W __attribute__((ext_vector_type(4)));
    using Tail=U __attribute__((ext_vector_type(4)));
    using X=U __attribute__((ext_vector_type(8)));
        Bytes lo[R];Tail hi[R];float base[R],bias[R]{}; W scales[R]{},mins[R]{};
        #pragma unroll
        for(int r=0;r<R;r++){
            int id=(first+r)*(width/256)+block;
            base[r]=ds::half_value(w.base[id]);
            if constexpr(bits==6){
                auto p=w.q+id*192;
                if constexpr(compact){
                    // One lane uses every other signed scale in an eight-byte group.
                    auto sc=w.sc+id*16+2*(lane&4);
                    int pos=(lane>>1)&1;
                    if constexpr(R==1){
                        W u,v;
                        __builtin_memcpy(&u,sc,4);__builtin_memcpy(&v,sc+4,4);
                        if(pos){u>>=8;v>>=8;}
                        scales[r]=(u&255)|((u>>8)&65280)|((v&255)<<16)|((v&16711680)<<8);
                    }else scales[r]=W(sc[pos])|(W(sc[pos+2])<<8)|(W(sc[pos+4])<<16)|(W(sc[pos+6])<<24);
                }
                __builtin_memcpy(&lo[r],p+(lane%8)*16,16);
                __builtin_memcpy(&hi[r],p+128+(lane%8)*8,8);
            }else{
                bias[r]=ds::half_value(w.bias[id]);
                // A lane consumes four consecutive six-bit scales and
                // minima. The high group ends at byte 5, so read from
                // byte 2 and discard the shared low byte in that case.
                int off=id*6+((lane&4)>>1);
                __builtin_memcpy(scales+r,w.sc+off,4);
                __builtin_memcpy(mins+r,w.mn+off,4);
                if(lane&4){scales[r]>>=8;mins[r]>>=8;}
            }
        }
        #pragma unroll Roll
        for(int g=0;g<4;g++){
            int col=(lane&4)*32+32*g+8*(lane&3);
            X values[N];
            #pragma unroll
            for(int t=0;t<N;t++){
                auto z=reinterpret_cast<const U*>(reinterpret_cast<const B*>(a+t)+from);
                __builtin_memcpy(&values[t],z+block*256+col,16);
            }
            #pragma unroll
            for(int r=0;r<R;r++){
                int id=(first+r)*(width/256)+block;
                W x,y;
                float d,shift=0;
                if constexpr(bits==6){
                    if constexpr(compact)d=base[r]*float(int8_t(scales[r]>>(g*8)));
                    else d=base[r]*float(int8_t(w.sc[id*16+col/16]));
                    x=lo[r][g];y=hi[r][g];
                }else{
                    auto z=w.q+id*160+col/8*5;
                    __builtin_memcpy(&x,z,4);y=z[4];
                    d=base[r]*float((scales[r]>>(g*6))&63);
                    shift=bias[r]*float((mins[r]>>(g*6))&63);
                }
                #pragma unroll
                for(int j=0;j<8;j++){
                    int code;
                    if constexpr(bits==6){
                        W v=j<4?x:(x>>24)|(y<<8);
                        code=int(v<<(26-6*(j&3)))>>26;
                    }else code=ds::extract_code<5>(x,y,j);
                    // Half base, six-bit unsigned scale and five-bit code
                    // have at most 22 significant bits before subtraction.
                    float q;
                    if constexpr(bits==5 && N!=4)q=fmaf(d,float(code),-shift);
                    else q=d*float(code)-shift;
                    #pragma unroll
                    for(int t=0;t<N;t++)acc[r][t]+=q*widen(values[t][j]);
                }
            }
        }

}
template<int N,int bits,int R,int Roll,int End,bool compact>
__global__ void fifth(State* __restrict__ a, Quant w,unsigned from,unsigned to){
    int lane=threadIdx.x&31, first=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*R;
    float acc[R][N]={};
    portion<N,bits,R,Roll,compact>(a,w,from,first,lane/8,lane,acc);
    float last[1][N]={};
    #pragma unroll
    for(int t=0;t<N;t++){
        float x=acc[0][t];
        #pragma unroll
        for(int r=1;r<R;r++){
            float z=__shfl_xor(acc[r][t],8*r,32);
            x=(lane/8==r)?z:x;
        }
        last[0][t]=x;
    }
    if(lane<8*R)portion<N,bits,1,End,compact>(a,w,from,first+lane/8,4,lane,last);
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<N;t++){
            float extra=r?__shfl_xor(last[0][t],8*r,32):last[0][t];
            float v=ds::sum(lane<8?extra:acc[r][t]);
            if(!lane)reinterpret_cast<U*>(reinterpret_cast<B*>(a+t)+to)[first+r]=narrow(v);
        }
    }
}


template<int N,int bits,int R,int Roll,bool compact>
__global__ void output_tile(State* __restrict__ a,ds::OutputGroups m,unsigned src,unsigned dst){
    constexpr int width=4096;
    int lane=threadIdx.x&31;
    int first=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*R;
    int group=blockIdx.y;
    Quant w=m.w[group];
    unsigned from=src+group*width*sizeof(U);
    unsigned to=dst+group*1024*sizeof(U);
// Shared by multirow and tiled_link. Keep the same expansion and reduction order.
    using Bytes=W __attribute__((ext_vector_type(4)));
    using Tail=U __attribute__((ext_vector_type(4)));
    using X=U __attribute__((ext_vector_type(8)));
    float acc[R][N]={};
    #pragma unroll 1
    for(int step=0;step<4;step++){
        int block=(lane>>3)+step*4;
        Bytes lo[R];Tail hi[R];float base[R],bias[R]{}; W scales[R]{},mins[R]{};
        #pragma unroll
        for(int r=0;r<R;r++){
            int id=(first+r)*(width/256)+block;
            base[r]=ds::half_value(w.base[id]);
            if constexpr(bits==6){
                auto p=w.q+id*192;
                if constexpr(compact){
                    // One lane uses every other signed scale in an eight-byte group.
                    auto sc=w.sc+id*16+2*(lane&4);
                    int pos=(lane>>1)&1;
                    W u,v;
                    __builtin_memcpy(&u,sc,4);
                    __builtin_memcpy(&v,sc+4,4);
                    // Select the four even or odd signed bytes in the 8-byte segment.
                    scales[r]=__builtin_amdgcn_perm(v,u,pos?0x07050301:0x06040200);
                }
                __builtin_memcpy(&lo[r],p+(lane%8)*16,16);
                __builtin_memcpy(&hi[r],p+128+(lane%8)*8,8);
            }else{
                bias[r]=ds::half_value(w.bias[id]);
                // A lane consumes four consecutive six-bit scales and
                // minima. The high group ends at byte 5, so read from
                // byte 2 and discard the shared low byte in that case.
                int off=id*6+((lane&4)>>1);
                __builtin_memcpy(scales+r,w.sc+off,4);
                __builtin_memcpy(mins+r,w.mn+off,4);
                if(lane&4){scales[r]>>=8;mins[r]>>=8;}
            }
        }
        #pragma unroll Roll
        for(int g=0;g<4;g++){
            int col=(lane&4)*32+32*g+8*(lane&3);
            X values[N];
            #pragma unroll
            for(int t=0;t<N;t++){
                auto z=reinterpret_cast<const U*>(reinterpret_cast<const B*>(a+t)+from);
                __builtin_memcpy(&values[t],z+block*256+col,16);
            }
            #pragma unroll
            for(int r=0;r<R;r++){
                int id=(first+r)*(width/256)+block;
                W x,y;
                float d,shift=0;
                if constexpr(bits==6){
                    if constexpr(compact)d=base[r]*float(int8_t(scales[r]>>(g*8)));
                    else d=base[r]*float(int8_t(w.sc[id*16+col/16]));
                    x=lo[r][g];y=hi[r][g];
                }else{
                    auto z=w.q+id*160+col/8*5;
                    if constexpr(compact){
                        unsigned b=(lane&3)*8;
                        auto aligned=z-(lane&3);
                        W u,v;
                        __builtin_memcpy(&u,aligned,4);
                        __builtin_memcpy(&v,aligned+4,4);
                        x=__builtin_amdgcn_alignbit(v,u,b);
                        y=(v>>b)&255;
                    }else{
                        __builtin_memcpy(&x,z,4);y=z[4];
                    }
                    d=base[r]*float((scales[r]>>(g*6))&63);
                    shift=bias[r]*float((mins[r]>>(g*6))&63);
                }
                #pragma unroll
                for(int j=0;j<8;j++){
                    int code;
                    if constexpr(bits==6){
                        W v=j<4?x:(x>>24)|(y<<8);
                        code=int(v<<(26-6*(j&3)))>>26;
                    }else code=ds::extract_code<5>(x,y,j);
                    // Half base, six-bit unsigned scale and five-bit code
                    // have at most 22 significant bits before subtraction.
                    float q;
                    if constexpr(bits==5)q=fmaf(d,float(code),-shift);
                    else q=d*float(code)-shift;
                    #pragma unroll
                    for(int t=0;t<N;t++)acc[r][t]+=q*widen(values[t][j]);
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<N;t++){
            float v=ds::sum(acc[r][t]);
            if(!lane)reinterpret_cast<U*>(reinterpret_cast<B*>(a+t)+to)[first+r]=narrow(v);
        }
    }

}

// The vocabulary kernel receives a rank-local contiguous range. Restrict
// this to the deployed Q6 geometry. Other callers retain project_many.
static int row_options=0;
void row_policy(int mask){row_options=mask;}
template<int N>bool rows_fast(State* a,const ds::OutputGroups& m,int groups,unsigned from,unsigned to,bool logits,Stream s){
    int rows=m.w[0].rows,k=m.w[0].width,bits=m.w[0].bits;
    if(!row_options)return false;
    if(logits){
        if(!(row_options&1)||groups!=1||k!=5120||bits!=6||rows!=64640||from!=offsetof(State,x))return false;
        if constexpr(N==3||N==4)
            head_rows<N,4,1,true,false><<<rows/16,128,0,s>>>(a,m.w[0]);
        else if constexpr(N==5)
            head_rows<N,2,2,true,true><<<rows/8,128,0,s>>>(a,m.w[0]);
        else if constexpr(N==6)
            head_rows<N,2,1,true,true><<<rows/8,128,0,s>>>(a,m.w[0]);
        else return false;
        return true;
    }
    if constexpr(N>=2 && N<=4){
        if(!(row_options&2))return false;
        if(k==1280 && groups==1){
            if(rows==16384 && from==offsetof(State,qr) && to==offsetof(State,qb)){
                if(bits==5){
                    if constexpr(N==2)fifth<N,5,4,1,4,true><<<rows/16,128,0,s>>>(a,m.w[0],from,to);
                    else fifth<N,5,4,1,1,false><<<rows/8,64,0,s>>>(a,m.w[0],from,to);
                    return true;
                }
                if(bits==6){
                    fifth<N,6,4,1,4,true><<<rows/4,32,0,s>>>(a,m.w[0],from,to);
                    return true;
                }
            }
            if(rows==5120 && bits==6 && from==offsetof(State,inner) && to==offsetof(State,shared)){
                fifth<N,6,4,1,4,true><<<rows/16,128,0,s>>>(a,m.w[0],from,to);
                return true;
            }
        }
        #define MANY(bits_,rows_,roll_) {multirow<N,bits_,rows_,roll_><<<dim3(rows/(4*rows_),groups),128,0,s>>>(a,m,from,to);return true;}

        if(k==1280 && rows==16384 && groups==1){
            if(bits==5){
                if constexpr(N==2)MANY(5,4,2)
                else MANY(5,4,1)
            }
            if(bits==6){
                if constexpr(N==2)MANY(6,2,4)
                else if constexpr(N==3){
                    multirow<3,6,4,1,false><<<rows/16,128,0,s>>>(a,m,from,to);
                    return true;
                }else MANY(6,4,1)
            }
        }
        if(k==1280 && rows==5120 && groups==1 && bits==6){
            if constexpr(N==2)multirow<N,6,2,4,false><<<rows/8,128,0,s>>>(a,m,from,to);
            else if constexpr(N==3)multirow<N,6,4,1,false><<<rows/16,128,0,s>>>(a,m,from,to);
            else multirow<N,6,2,1,false><<<rows/8,128,0,s>>>(a,m,from,to);
            return true;
        }
        if(k==4096 && ((rows==1024 && groups==4)||(rows==5120 && groups==1))){
            // 4096 input columns per group. Mode bit 4 forces the previous
            // dispatch for a same-object comparison on the same GPU.
            if(!(row_options&4)){
                if(bits==5){
                    if constexpr(N==2)output_tile<N,5,2,4,true><<<dim3(rows/8,groups),128,0,s>>>(a,m,from,to);
                    else output_tile<N,5,4,1,true><<<dim3(rows/16,groups),128,0,s>>>(a,m,from,to);
                    return true;
                }
                if(bits==6){
                    if constexpr(N==2)output_tile<N,6,2,4,true><<<dim3(rows/8,groups),128,0,s>>>(a,m,from,to);
                    else output_tile<N,6,4,1,false><<<dim3(rows/8,groups),64,0,s>>>(a,m,from,to);
                    return true;
                }
            }
            if(bits==5){
                if constexpr(N==2)MANY(5,2,4)
                else MANY(5,4,1)
            }
            if(bits==6){
                if constexpr(N==2)MANY(6,2,4)
                if constexpr(N==4)MANY(6,1,4)
            }
        }
        #undef MANY
    }
    return false;
}

