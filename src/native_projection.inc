// A wave reads 256 adjacent coefficients. Four lanes share a scale.
// gfx1201 uses OCP E4M3, including the finite values above 240.
using NativeVec = U __attribute__((ext_vector_type(8)));
template<int format,bool stream=false> __device__ __forceinline__
void native_coefficients(Quant w,int row,int col,float (&values)[8]){
    const int i=row*w.width+col;
    if constexpr(format==bf16_matrix){
        NativeVec raw;
        __builtin_memcpy(&raw,w.q+2*i,sizeof(raw));
        #pragma unroll
        for(int k=0;k<8;k++)values[k]=widen(raw[k]);
    }else if constexpr(format==bf16_head){
        const B* p=w.q+(i>>8)*384;
        const int lane=(i&255)>>3;
        W low[2],top;
        __builtin_memcpy(low,p+lane*8,8);
        __builtin_memcpy(&top,p+256+lane*4,4);
        #pragma unroll
        for(int k=0;k<8;k++){
            W m=(low[k/4]>>(8*(k&3)))&255;
            W e=(top>>(4*k))&15;
            values[k]=__uint_as_float(((m&127)<<16)|((m&128)<<24)|((112+e)<<23));
        }
        // Identify any 0xF nibble before taking the rare exception path.
        W pairs=top&(top>>1);
        if(pairs&(pairs>>2)&0x11111111){
            #pragma unroll
            for(int k=0;k<8;k++)if(((top>>(4*k))&15)==15){
                unsigned id=(low[k/4]>>(8*(k&3)))&255;
                values[k]=widen(w.base[row*32+id]);
            }
        }
    }else{
        static_assert(format==mx8);
        uint32_t code[2];
        if constexpr(stream){
            using Words=uint32_t __attribute__((ext_vector_type(2)));
            auto packed=__builtin_nontemporal_load(reinterpret_cast<const Words*>(w.q+i));
            code[0]=packed[0];code[1]=packed[1];
        }else __builtin_memcpy(code,w.q+i,8);
        const W exp=w.sc[(row>>5)*(w.width>>5)+(col>>5)];
        const float scale=__uint_as_float(exp<<23);
        #pragma unroll
        for(int j=0;j<2;j++){
#if defined(__HIP_DEVICE_COMPILE__)
            auto lo=__builtin_amdgcn_cvt_pk_f32_fp8(code[j],false);
            auto hi=__builtin_amdgcn_cvt_pk_f32_fp8(code[j],true);
            values[4*j]=lo[0]*scale;
            values[4*j+1]=lo[1]*scale;
            values[4*j+2]=hi[0]*scale;
            values[4*j+3]=hi[1]*scale;
#else
            (void)scale;
#endif
        }
    }
}
template<int format> __device__ __forceinline__
float native_dot(Quant w,const U* x,int row){
    float acc=0;
    for(int col=(threadIdx.x&31)*8;col<w.width;col+=256){
        float v[8];
        native_coefficients<format>(w,row,col,v);
        NativeVec a;
        __builtin_memcpy(&a,x+col,sizeof(a));
        #pragma unroll
        for(int k=0;k<8;k++)acc+=v[k]*widen(a[k]);
    }
    return sum(acc);
}
template<> __device__ __forceinline__ float dot<mx8>(Quant w,const U* x,int row){
    return native_dot<mx8>(w,x,row);
}
template<> __device__ __forceinline__ float dot<bf16_matrix>(Quant w,const U* x,int row){
    return native_dot<bf16_matrix>(w,x,row);
}
template<> __device__ __forceinline__ float dot<bf16_head>(Quant w,const U* x,int row){
    return native_dot<bf16_head>(w,x,row);
}
__global__ void expand_mx8(Quant w,U* out,int first,int count,int pad){
    int i=(blockIdx.x*256+threadIdx.x)*8;
    if(i>=count)return;
    int idx=first+i;
    float v[8];
    native_coefficients<mx8>(w,idx/w.width,idx%w.width,v);
    NativeVec a;
    #pragma unroll
    for(int k=0;k<8;k++)a[k]=narrow(v[k]);
    __builtin_memcpy(out+i+(i>>12)*pad,&a,sizeof(a));
}

// Write one 16-row by 128-column block directly into the WMMA layout.
// Each lane reads eight consecutive codes. Adjacent groups of sixteen
// output vectors cover the same eight columns in sixteen successive rows.
__global__ void panel_mx8(Quant w,NativeVec* __restrict__ output,int first){
    int r=threadIdx.x/16,c=threadIdx.x%16;
    int row=first+blockIdx.y*16+r;
    int col=blockIdx.x*128+c*8;
    float values[8];
    native_coefficients<mx8>(w,row,col,values);
    NativeVec result;
    #pragma unroll
    for(int j=0;j<8;j++)result[j]=narrow(values[j]);
    output[blockIdx.y*2*w.width+blockIdx.x*256+c*16+r]=result;
}
