// Each group of 256 weights fits into 8 packed lanes. Each lane consumes
// four runs of eight codes in the original order. Store the first four
// bytes of each run together, then its remaining one or two bytes.
// Only the dense Q5 and Q6 projections change. The native MXFP4 expert
// buffers and checkpoint bytes are never touched.
template<int bits> __global__ void stripe_codes(B* data,int blocks,bool enable){
    int group=blockIdx.x*8+threadIdx.x/32;
    int t=threadIdx.x%32,lane=(t&3)+((t&16)>>2),run=(t>>2)&3;
    B* plain=data+group*32*bits;
    B* low=plain+lane*16+run*4;
    B* high=plain+128+(lane*4+run)*(bits-4);
    B* initial=plain+t*bits;
    W a=0;U b=0;
    if(group<blocks){
        __builtin_memcpy(&a,enable?initial:low,4);
        __builtin_memcpy(&b,enable?initial+4:high,bits-4);
    }
    __syncthreads();
    if(group<blocks){
        __builtin_memcpy(enable?low:initial,&a,4);
        __builtin_memcpy(enable?high:initial+4,&b,bits-4);
    }
}
void stripe(Quant& w,Stream s,bool enable){
    if(!w.q || w.bits==8 || enable==w.striped)return;
    int n=w.width/256*w.rows;
    if(w.bits==6)stripe_codes<6><<<(n+7)/8,256,0,s>>>(const_cast<B*>(w.q),n,enable);
    else stripe_codes<5><<<(n+7)/8,256,0,s>>>(const_cast<B*>(w.q),n,enable);
    w.striped=enable;
}
template<int bits> __device__ __forceinline__ int extract_code(W a,W b,int j){
    W word=j<4?a:(a>>(4*bits))|(b<<(32-4*bits));
    int code=int((word>>((j&3)*bits))&((1<<bits)-1));
    if constexpr(bits==6)code=(code^32)-32;
    return code;
}
template<int bits> __device__ __forceinline__ float striped_dot(Quant w,const U* x,int r){
    const int lane=threadIdx.x%32;
    float acc=0;
    using Low=W __attribute__((ext_vector_type(4)));
    using High=std::conditional_t<bits==6,U,B>;
    using Tail=High __attribute__((ext_vector_type(4)));
    using Values=U __attribute__((ext_vector_type(8)));
    for(int t=(lane/8)*256;t<w.width;t+=1024){
        int group=(r*w.width+t)/256;
        const B* p=w.q+group*(32*bits);
        Low lo=*reinterpret_cast<const Low*>(p+(lane%8)*16);
        Tail hi=*reinterpret_cast<const Tail*>(p+128+(lane%8)*4*(bits-4));
        float d=half_value(w.base[group]),dm=0;
        if constexpr(bits==5)dm=half_value(w.bias[group]);
        #pragma unroll
        for(int g=0;g<4;g++){
            int k=(lane&4)*32+32*g+8*(lane&3);
            float scale,offset=0;
            if constexpr(bits==6)scale=d*float((int8_t)w.sc[group*16+k/16]);
            else{
                scale=d*bits6(w.sc,group*8+k/32);
                offset=dm*bits6(w.mn,group*8+k/32);
            }
            Values row;
            __builtin_memcpy(&row,x+t+k,sizeof(row));
            #pragma unroll
            for(int i=0;i<8;i++){
                float coef=scale*float(extract_code<bits>(lo[g],hi[g],i))-offset;
                acc+=coef*widen(row[i]);
            }
        }
    }
    return sum(acc);
}
