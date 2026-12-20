// Verification only. The reference uses dynamic matrix widths. For
// selected shapes the packed projection reads the same 8-value runs
// with a fixed inner length and an empirically selected unroll factor.
template<int N,int bits,int K,int fold>
__device__ __forceinline__ void known_row(State* __restrict__ a,Quant w,int r,
                                          unsigned input,unsigned output){
    int lane=threadIdx.x%32;
    float sums[N]={};
    #pragma unroll 1
    for(int t=(lane/8)*256;t<K;t+=1024){
        int block=r*(K/256)+t/256;
        const B* p=w.q+block*(32*bits);
        using Low=W __attribute__((ext_vector_type(4)));
        using Tail=U __attribute__((ext_vector_type(4)));
        Low lo{};Tail hi{};
        float d=ds::half_value(w.base[block]),dm=0;
        if constexpr(bits==6){
            lo=*reinterpret_cast<const Low*>(p+(lane%8)*16);
            hi=*reinterpret_cast<const Tail*>(p+128+(lane%8)*8);
        }else dm=ds::half_value(w.bias[block]);
        // Try letting the compiler schedule one, two or four runs per lane.
        #pragma unroll fold
        for(int g=0;g<4;g++){
            int k=(lane&4)*32+32*g+8*(lane&3);
            float scale,shift=0;
            W x,y;
            if constexpr(bits==6){
                scale=d*float((int8_t)w.sc[block*16+k/16]);
                x=lo[g];y=hi[g];
            }else{
                scale=d*ds::bits6(w.sc,block*8+k/32);
                shift=dm*ds::bits6(w.mn,block*8+k/32);
                auto q=p+(k/8)*5;
                __builtin_memcpy(&x,q,4);
                y=q[4];
            }
            float coeffs[8];
            #pragma unroll
            for(int i=0;i<8;i++)coeffs[i]=scale*float(ds::extract_code<bits>(x,y,i))-shift;
            accumulate<N>(sums,a,input,t+k,coeffs);
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float v=ds::sum(sums[t]);
        if(!lane)reinterpret_cast<U*>(reinterpret_cast<B*>(a+t)+output)[r]=narrow(v);
    }
}
template<int N,int bits,int K,int fold>
__global__ void known(State* __restrict__ a,ds::OutputGroups matrices,
                       unsigned input,unsigned output,int group_step){
    int r=blockIdx.x*4+threadIdx.x/32;
    int group=blockIdx.y;
    auto w=matrices.w[group];
    input+=group*K*sizeof(U);
    output+=group*group_step*sizeof(U);
    known_row<N,bits,K,fold>(a,w,r,input,output);
}
