// One wave reads a contiguous group of rows. The original lane-to-K
// mapping and the original sum order within each output are fixed.
// R rows share each vector of activation bytes and issue independent
// FP32 products to expose more work to the scheduler.
template<int bits,int R,int steps,int block=128,class T=U>
__global__ __launch_bounds__(block) void row_group(Quant m,const U* __restrict__ x,T* __restrict__ out){
    int lane=threadIdx.x&31;
    int row=((blockIdx.x*block+threadIdx.x)>>5)*R;
    if(row>=m.rows)return;
    float acc[R]={};
    constexpr int stride=bits==8?32:256;
    const int left=bits==8?lane:lane/8;
    #pragma unroll steps
    for(int t=left*stride;t<m.width;t+=1024){
        using Low=W __attribute__((ext_vector_type(4)));
        using High=U __attribute__((ext_vector_type(4)));
        Low lo[R];High hi[R];
        float factor[R],zero[R];
        #pragma unroll
        for(int z=0;z<R;z++){
            int offset=(row+z)*m.width+t;
            factor[z]=half_value(m.base[offset/stride]);
            if constexpr(bits==5)zero[z]=half_value(m.bias[offset/256]);
            if constexpr(bits==6){
                const B* p=m.q+(offset/256)*192;
                lo[z]=*reinterpret_cast<const Low*>(p+(lane&7)*16);
                hi[z]=*reinterpret_cast<const High*>(p+128+(lane&7)*8);
            }
        }
        #pragma unroll
        for(int g=0;g<4;g++){
            int k=bits==8?g*8:(lane&4)*32+g*32+8*(lane&3);
            EightBF values;
            __builtin_memcpy(&values,x+t+k,sizeof(values));
            #pragma unroll
            for(int z=0;z<R;z++){
                int at=(row+z)*m.width+t+k;
                float scale=factor[z],offset=0.f;
                W a,b;
                if constexpr(bits==8){
                    __builtin_memcpy(&a,m.q+at,4);
                    __builtin_memcpy(&b,m.q+at+4,4);
                }else if constexpr(bits==6){
                    a=lo[z][g];b=(a>>24)|(W(hi[z][g])<<8);
                    scale*=float((int8_t)m.sc[at/16]);
                }else{
                    const B* p=m.q+(at/8)*5;
                    __builtin_memcpy(&a,p,4);
                    b=(a>>20)|(W(p[4])<<12);
                    scale*=bits6(m.sc,at/32);
                    offset=zero[z]*bits6(m.mn,at/32);
                }
                #pragma unroll
                for(int j=0;j<8;j++){
                    W word=j<4?a:b;
                    int q;
                    if constexpr(bits==5)q=int(word>>((j&3)*5))&31;
                    else q=int(word<<(32-bits-((j&3)*bits)))>>(32-bits);
                    float coeff=scale*float(q)-offset;
                    acc[z]+=coeff*widen(values[j]);
                }
            }
        }
    }
    #pragma unroll
    for(int z=0;z<R;z++){
        float y=sum(acc[z]);
        if(!lane){if constexpr(sizeof(T)==2)out[row+z]=narrow(y);else out[row+z]=y;}
    }
}
template<int bits,class T> static void launch_rows(Quant m,const U* x,T* out,Stream s,int mode){
    int n=m.rows;
    switch(mode){
        case 1:row_group<bits,1,1><<<n/4,128,0,s>>>(m,x,out);break;
        case 2:row_group<bits,1,2><<<n/4,128,0,s>>>(m,x,out);break;
        case 3:row_group<bits,2,1><<<n/8,128,0,s>>>(m,x,out);break;
        case 4:row_group<bits,2,2><<<n/8,128,0,s>>>(m,x,out);break;
        case 5:row_group<bits,4,1><<<n/16,128,0,s>>>(m,x,out);break;
        case 6:row_group<bits,1,1,64><<<n/2,64,0,s>>>(m,x,out);break;
        case 7:row_group<bits,1,1,256><<<n/8,256,0,s>>>(m,x,out);break;
        default:throw std::runtime_error("invalid row variant");
    }
}
template<class T> void test_rows(Quant m,const U* x,T* out,Stream s,int mode){
    if(mode==0){project(m,x,out,s);return;}
    if(m.rows%16 || m.width%256 || (m.bits==6)!=m.striped)throw std::runtime_error("row geometry");
    if(m.bits==5)launch_rows<5>(m,x,out,s,mode);
    else if(m.bits==6)launch_rows<6>(m,x,out,s,mode);
    else if(m.bits==8)launch_rows<8>(m,x,out,s,mode);
    else throw std::runtime_error("row encoding");
}
