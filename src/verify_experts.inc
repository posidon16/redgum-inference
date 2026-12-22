// A repeated expert has identical weights but a different input for each
// occurrence. Pack up to three output locations in one integer. Each dot
// keeps the same E2M1 scale, FMA order and 32-lane reduction tree.
namespace verify {

// Transpose each quartet of byte columns inside its four-lane group.
// The short down tail has exactly four active lanes, also a full quartet.
__device__ __forceinline__ word quartet(const B* p,int lane){
    word a;
    __builtin_memcpy(&a,p+4*lane,4);
    word b=__builtin_amdgcn_mov_dpp(a,0xb1,15,15,false);
    word t=__builtin_amdgcn_perm(b,a,(lane&1)?0x03070105u:0x06020400u);
    word z=__builtin_amdgcn_mov_dpp(t,0x4e,15,15,false);
    return __builtin_amdgcn_perm(z,t,(lane&2)?0x03020706u:0x05040100u);
}

// Share input loads across gate and up, or across adjacent down rows.
// Each output retains its own accumulator and the original reduction tree.
constexpr int expert_waves=4,gate_rows=2,down_rows=4;
template<int K,int N,int M,bool packed=mx::packed,int gate_count=gate_rows> __device__ __forceinline__ void dot_rows(
        const B* __restrict__ w,const U* const (&x)[N],int lane,U (&out)[M][N]){
    using Layout=mx::Layout<packed>;
    float values[M][N]={};
    #pragma unroll 1
    for(int b=lane;b<(K==F?32:K/32);b+=32){
        constexpr int n=32;
        const int offset=packed && n==32?16:n;
        #pragma unroll
        for(int m=0;m<M;m++){
            // Gate rows precede the corresponding rows in the up matrix.
            int offset_bytes=K==D ? (m%gate_count)*Layout::gate+(m/gate_count)*Layout::matrix
                                  : m*Layout::down;
            auto p=w+offset_bytes+(b/32)*Layout::tile;
            if constexpr(packed && ((N<=2 && M==4) || (K==F && N==1 && M==8))){
                if(n==32){
                    // A scale is shared across 32 MXFP4 weights. Generate two
                    // lookup tables for the high and next byte of each FP32 value.
                    // For a packed scale q the BF16 exponents are 111+q to 114+q.
                    word q=(p[lane&15]>>(lane>=16?4:0))&15;
                    word even=q>>1;
                    word top0=even*0x01010100u+((q&1)?0x38383800u:0x38383700u);
                    word top1=even*0x01010101u+((q&1)?0x39393939u:0x39393838u);
                    word low0=(q&1)?0xc0800000u:0x40008000u;
                    word low1=(q&1)?0xc0804000u:0x4000c080u;
                    word bits[4];
                    #pragma unroll
                    for(int g=0;g<4;g++)bits[g]=quartet(p+offset+n*(4*g),lane);
                    #pragma unroll
                    for(int g=0;g<4;g++){
                        using Vec=U __attribute__((ext_vector_type(8)));
                        Vec v[N];
                        #pragma unroll
                        for(int r=0;r<N;r++)__builtin_memcpy(&v[r],x[r]+b*32+g*8,16);
                        #pragma unroll
                        for(int t=0;t<2;t++){
                            word idx=bits[g]>>(t*4);
                            word select=idx&0x07070707u;
                            word top=__builtin_amdgcn_perm(top1,top0,select)|((idx&0x08080808u)<<4);
                            word middle=__builtin_amdgcn_perm(low1,low0,select);
                            #pragma unroll
                            for(int i=0;i<4;i++){
                                float q=__uint_as_float(__builtin_amdgcn_perm(top,middle,0x04000c0cu+0x01010000u*i));
                                #pragma unroll
                                for(int r=0;r<N;r++)values[m][r]=fmaf(q,widen(v[r][t*4+i]),values[m][r]);
                            }
                        }
                    }
                    continue;
                }
            }
            float scale=scale_value<packed>(p,lane,n);
            word bits[4];
            #pragma unroll
            for(int g=0;g<4;g++)bits[g]=quartet(p+offset+n*(4*g),lane);
            #pragma unroll
            for(int g=0;g<4;g++){
                using Vec=U __attribute__((ext_vector_type(8)));
                Vec v[N];
                #pragma unroll
                for(int r=0;r<N;r++)__builtin_memcpy(&v[r],x[r]+b*32+g*8,16);
                #pragma unroll
                for(int t=0;t<2;t++){
                    word idx=bits[g]>>(t*4);
                    word mag=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,idx&0x07070707u);
                    word signs=mag|((idx&0x08080808u)<<4);
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        U raw=U(((signs>>(8*i))&255)<<8);
                        float q=scale*float(__builtin_bit_cast(_Float16,raw));
                        #pragma unroll
                        for(int r=0;r<N;r++)values[m][r]=fmaf(q,widen(v[r][t*4+i]),values[m][r]);
                    }
                }
            }
        }
    }
    if constexpr(K==F){
        // Row m uses lanes 4m through 4m+3 for its last 128 inputs.
        // Move its first four partial sums to those lanes, add the tail
        // in the original order, then undo the shuffle before reducing.
        // Down tails retain their four uncompressed exponent bytes.
        static_assert(F==1152 && M>=1 && M<=8);
        float last[N];
        #pragma unroll
        for(int r=0;r<N;r++){
            float z=values[0][r];
            #pragma unroll
            for(int m=1;m<M;m++){
                float v=__shfl_xor(values[m][r],m*4,32);
                if(lane/4==m)z=v;
            }
            last[r]=z;
        }
        if(lane<4*M){
            int slot=lane&3;
            auto p=w+(lane/4)*Layout::down+Layout::tile;
            float scale=scale_value<packed>(p,slot,4);
            word bits[4];
            #pragma unroll
            for(int g=0;g<4;g++)bits[g]=quartet(p+4+16*g,slot);
            #pragma unroll
            for(int g=0;g<4;g++){
                using Vec=U __attribute__((ext_vector_type(8)));
                Vec v[N];
                #pragma unroll
                for(int r=0;r<N;r++)__builtin_memcpy(&v[r],x[r]+1024+slot*32+g*8,16);
                #pragma unroll
                for(int t=0;t<2;t++){
                    word idx=bits[g]>>(t*4);
                    word mag=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,idx&0x07070707u);
                    word signs=mag|((idx&0x08080808u)<<4);
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        U raw=U(((signs>>(8*i))&255)<<8);
                        float q=scale*float(__builtin_bit_cast(_Float16,raw));
                        #pragma unroll
                        for(int r=0;r<N;r++)last[r]=fmaf(q,widen(v[r][t*4+i]),last[r]);
                    }
                }
            }
        }
        #pragma unroll
        for(int m=0;m<M;m++){
            #pragma unroll
            for(int r=0;r<N;r++){
                float s=m?__shfl_xor(last[r],4*m,32):last[r];
                out[m][r]=narrow(ds::sum(lane<4?s:values[m][r]));
            }
        }
        return;
    }
    #pragma unroll
    for(int m=0;m<M;m++){
        #pragma unroll
        for(int r=0;r<N;r++)out[m][r]=narrow(ds::sum(values[m][r]));
    }
}
template<bool down,int N> __device__ __forceinline__ void apply_rows(const Group& g,const float* lut){
    int lane=threadIdx.x&31,row=blockIdx.x*expert_waves+threadIdx.x/32;
    int job=blockIdx.y,where=g.loc[job];
    const U* x[N];
    U* y[N];
    #pragma unroll
    for(int t=0;t<N;t++){
        int id=((where>>(6*t))&63)-1;
        auto& a=g.state[id/6];
        x[t]=down?a.all[id%6]:a.work.x;
        y[t]=down?a.gpu[id%6]:a.all[id%6];
    }
    auto w=g.weights[job];
    if constexpr(down){
        w+=2*matrix+row*down_rows*mx::Active::down;
        U output[down_rows][N];
        dot_rows<F,N,down_rows>(w,x,lane,output);
        if(!lane){
            #pragma unroll
            for(int t=0;t<N;t++){
                #pragma unroll
                for(int m=0;m<down_rows;m++)y[t][down_rows*row+m]=output[m][t];
            }
        }
    }else{
        constexpr int rows=gate_rows;
        w+=row*rows*mx::Active::gate;
        U pair[2*rows][N];
        dot_rows<D,N,2*rows>(w,x,lane,pair);
        #pragma unroll
        for(int t=0;t<N;t++){
            #pragma unroll
            for(int r=0;r<rows;r++){
                U value=narrow(lut[pair[r][t]]*fminf(10.f,fmaxf(-10.f,widen(pair[rows+r][t]))));
                if(!lane)y[t][row*rows+r]=value;
            }
        }
    }
}
static_assert(F%(expert_waves*gate_rows)==0 && D%(expert_waves*down_rows)==0);
template<bool down,int max_group> __global__ void reuse(Group g,const float* table){
    if constexpr(max_group>=3)if(g.loc[blockIdx.y]>=4096){apply_rows<down,3>(g,table);return;}
    if constexpr(max_group>=2)if(g.loc[blockIdx.y]>=64){apply_rows<down,2>(g,table);return;}
    apply_rows<down,1>(g,table);
}
void repeated(const Group& src,const float* table,int max_rows,Stream s,hipEvent_t down_ready){
    if(!src.count)return;
    Group g{};g.state=src.state;
    int n[36]{};
    for(int i=0;i<src.count;i++){
        int j=0;
        for(;j<g.count;j++)if(g.weights[j]==src.weights[i] && n[j]<max_rows)break;
        if(j==g.count)g.weights[g.count++]=src.weights[i];
        g.loc[j]|=(src.loc[i]+1)<<(6*n[j]++);
    }
    // Retain the grouping order but avoid reserving registers for
    // three positions when every expert serves only one or two.
    int largest=1;
    for(int j=0;j<g.count;j++)if(n[j]>largest)largest=n[j];
    auto launch=[&]<int limit>(){
        reuse<false,limit><<<dim3(F/(expert_waves*gate_rows),g.count),32*expert_waves,0,s>>>(g,table);
        if(down_ready)GPU(hipStreamWaitEvent(s,down_ready,0));
        reuse<true,limit><<<dim3(D/(expert_waves*down_rows),g.count),32*expert_waves,0,s>>>(g,table);
    };
    if(largest==1)launch.template operator()<1>();
    else if(largest==2)launch.template operator()<2>();
    else launch.template operator()<3>();
}
}
