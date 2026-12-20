// Shared by multirow and tiled_link. Keep the same expansion and reduction order.
    using Bytes=W __attribute__((ext_vector_type(4)));
    using Tail=U __attribute__((ext_vector_type(4)));
    using X=U __attribute__((ext_vector_type(8)));
    float acc[R][N]={};
    #pragma unroll 1
    for(int block=lane/8;block<width/256;block+=4){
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
    #pragma unroll
    for(int r=0;r<R;r++){
        #pragma unroll
        for(int t=0;t<N;t++){
            float v=ds::sum(acc[r][t]);
            if(!lane)reinterpret_cast<U*>(reinterpret_cast<B*>(a+t)+to)[first+r]=narrow(v);
        }
    }
