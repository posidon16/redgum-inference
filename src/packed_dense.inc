// Test vector input loads and paired 24-bit extracts from each group
// of eight Q5/Q6 codes. Keep the original lane assignment and summation
// order. Even the last group reads exactly five or six bytes.
using EightBF=U __attribute__((ext_vector_type(8)));
template<int bits,int width>
__device__ __forceinline__ float dense_vector(const Quant& w,const U* __restrict__ x,int r){
    const int lane=threadIdx.x%32;
    const int K=width?width:w.width;
    float acc=0;
    for(int start=(lane/8)*256;start<K;start+=1024){
        int group=r*K+start;
        float d=half_value(w.base[group/256]);
        float dm=0;
        if constexpr(bits==5)dm=half_value(w.bias[group/256]);
        #pragma unroll
        for(int g=0;g<4;g++){
            int offset=(lane&4)*32+32*g+8*(lane&3);
            int at=group+offset;
            const B* p=w.q+at/8*bits;
            W a,b;
            __builtin_memcpy(&a,p,4);
            float scale,shift;
            if constexpr(bits==6){
                U high;__builtin_memcpy(&high,p+4,2);
                b=(a>>24)|(W(high)<<8);
                scale=d*float((int8_t)w.sc[at/16]);shift=0;
            }else{
                b=(a>>20)|(W(p[4])<<12);
                scale=d*bits6(w.sc,at/32);
                shift=dm*bits6(w.mn,at/32);
            }
            EightBF xx;
            __builtin_memcpy(&xx,x+start+offset,sizeof(xx));
            #pragma unroll
            for(int i=0;i<8;i++){
                W slice=i<4?a:b;
                int q=(slice>>((i%4)*bits))&((1<<bits)-1);
                if constexpr(bits==6)q=(q^32)-32;
                float v=scale*float(q)-shift;
                acc+=v*widen(xx[i]);
            }
        }
    }
    return sum(acc);
}
template<int bits,int width> __global__ void vector_project(Quant w,const U* x,U* out){
    int row=blockIdx.x*4+threadIdx.x/32;
    if(row>=w.rows)return;
    float v=dense_vector<bits,width>(w,x,row);
    if(!(threadIdx.x&31))out[row]=narrow(v);
}
template<int bits> void vector_select(Quant w,const U* x,U* out,Stream s,int kind){
    int n=(w.rows+3)/4;
    if(kind==2 && w.width==1280)vector_project<bits,1280><<<n,128,0,s>>>(w,x,out);
    else if(kind==2 && w.width==4096)vector_project<bits,4096><<<n,128,0,s>>>(w,x,out);
    else if(kind==2 && w.width==5120)vector_project<bits,5120><<<n,128,0,s>>>(w,x,out);
    else vector_project<bits,0><<<n,128,0,s>>>(w,x,out);
}
void test_linear(Quant w,const U* x,U* out,Stream s,int kind){
    if(kind && w.bits==6)vector_select<6>(w,x,out,s,kind);
    else if(kind && w.bits==5)vector_select<5>(w,x,out,s,kind);
    else linear(w,x,out,s);
}
