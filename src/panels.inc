// Pack 16x16 WMMA panels. The two half waves read adjacent 256-byte stripes.
namespace ds{
__global__ void panels(const U* x,I8* out,int rows,int stride){
    int row=blockIdx.y*16+(threadIdx.x&15),sub=(threadIdx.x>>4)&1;
    int tile=blockIdx.x*8+threadIdx.x/32;
    if(tile>=stride/16)return;
    I8 v=row<rows?*reinterpret_cast<const I8*>(x+row*stride+tile*16+8*sub):I8{};
    out[(blockIdx.y*(stride/16)+tile)*32+(threadIdx.x&31)]=v;
}
template<int M,int N,int G,int Mode,int Roll=2>
__global__ void panelgemm(const U* __restrict__ a,const U* __restrict__ b,U* __restrict__ c,int rows,int cols,int k,int xs,int ys,int bs){
    int lane=threadIdx.x%32,id=lane%16;
    int bx=blockIdx.x,by=blockIdx.y;
    int start=(by/G)*G,within=(by-start)*gridDim.x+bx;
    int height=min(G,int(gridDim.y)-start);
    bx=within/height;by=start+within%height;
    int row=by*M,col=(bx*4+threadIdx.x/32)*N;
    if(col*16>=cols)return;
    F8 acc[M][N]{};
    #pragma unroll Roll
    for(int t=0;t<k;t+=16){
        I8 x[M],y[N];
        #pragma unroll
        for(int m=0;m<M;m++){
            int i=(row+m)*16+id;
            if constexpr(Mode&1)x[m]=i<rows?reinterpret_cast<const I8*>(a)[2*((row+m)*xs+t)+lane]:I8{};
            else x[m]=i<rows?*reinterpret_cast<const I8*>(a+i*xs+t+(lane/16)*8):I8{};
        }
        #pragma unroll
        for(int n=0;n<N;n++){
            int j=(col+n)*16+id;
            if constexpr(Mode&2)y[n]=j<cols?reinterpret_cast<const I8*>(b)[2*((col+n)*bs+t)+lane]:I8{};
            else y[n]=j<cols?*reinterpret_cast<const I8*>(b+j*bs+t+(lane/16)*8):I8{};
        }
        #pragma unroll
        for(int m=0;m<M;m++){
            #pragma unroll
            for(int n=0;n<N;n++)acc[m][n]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x[m],y[n],acc[m][n]);
        }
    }
    #pragma unroll
    for(int m=0;m<M;m++){
        #pragma unroll
        for(int n=0;n<N;n++){
            int j=(col+n)*16+id;
            #pragma unroll
            for(int i=0;i<8;i++){
                int r=(row+m)*16+8*(lane/16)+i;
                if(r<rows && j<cols)c[r*ys+j]=bf16_bits(acc[m][n][i]);
            }
        }
    }
}
void packpanel(const U*x,U*y,int n,int xs,Stream s){
    panels<<<dim3((xs+127)/128,(n+15)/16),256,0,s>>>(x,reinterpret_cast<I8*>(y),n,xs);
}
void runpanel(const U*x,const U*w,U*y,U*a,U*b,int n,int cols,int k,int xs,int ys,int bs,Stream s){
    packpanel(x,a,n,xs,s);
    // Native projections may have already filled b while decoding.
    if(w)packpanel(w,b,cols,bs,s);
    panelgemm<4,4,8,3,2><<<dim3((cols+255)/256,(n+63)/64),128,0,s>>>(a,b,y,n,cols,k,xs,ys,bs);
}

// One 16-by-128 block in shared memory transposes the row vectors before
// the coalesced WMMA stores. Kept separate from the four-scale tail path.
template<int K>
__global__ void grouped_unpack(const B* packed,U* out){
    int t=threadIdx.x;
    int panel=blockIdx.x%(K/128);
    int slab=blockIdx.x/(K/128);
    int rr=t/16;
    int s=t%16;
    int r=slab*16+rr;
    int k=panel*16+s;
    int block=k/4,lane=block%32,g=k%4;
    const B* tile=packed+r*(K==5120?mx::Active::gate:mx::Active::down)+(block/32)*mx::Active::tile;
    int n=min(32,K/32-(block/32)*32);
    bool compact=mx::packed && n==32;
    W e=compact?112+((tile[lane&15]>>(lane>=16?4:0))&15):tile[lane];
    float mult=__uint_as_float(e>=2?(e-1)<<23:0x200000u<<e);
    const B* src=tile+(compact?16:n)+n*(4*g)+(lane/4)*16+(lane%4);
    I8 value{};
    #pragma unroll
    for(int i=0;i<4;i++){
        W pair=src[i*4];
        #pragma unroll
        for(int j=0;j<2;j++){
            W nib=(pair>>(4*j))&15;
            W mag=nib&7;
            W result=mag ? ((e-1)<<7)+(mag==1?0:mag*64) : 0;
            U v=((nib&8)<<12)|result;
            if(!compact){
                W byte=__builtin_amdgcn_perm(0x4a484644u,0x42403c00u,nib&7)&255;
                U h=U((byte<<8)|((nib&8)<<12));
                v=bf16_bits(float(__builtin_bit_cast(_Float16,h))*mult);
            }
            value[i+4*j]=v;
        }
    }
    {
        __shared__ I8 shared[16][17];
        shared[rr][s]=value;
        __syncthreads();
        rr=t%16;s=t/16;value=shared[rr][s];
    }
    reinterpret_cast<I8*>(out)[slab*(2*K)+panel*256+s*16+rr]=value;
}

void projected_gate(const B* w,const U* x,U* weights,U* y,int n,Stream s){
    constexpr int cols=2304,k=5120;
    grouped_unpack<k><<<cols*k/(16*128),256,0,s>>>(w,weights);
    panelgemm<4,4,8,2,2><<<dim3(cols/256,(n+63)/64),128,0,s>>>(x,weights,y,n,cols,k,k,cols,k);
}
}
