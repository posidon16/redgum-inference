#pragma once
#include "expert.hpp"
#include <numeric>
#include <span>

namespace flash {
using Vector=std::array<u16,hidden>;
using Scores=std::array<float,experts>;
struct Route {int id[chosen]; float scale[chosen];};
inline Route choose(const Scores& logits,const Scores& correction){
    Scores unadjusted,adjusted;
    std::array<int,experts> ids;
    for(int i=0;i<experts;++i){
        ids[i]=i;
        float z=logits[i];
        unadjusted[i]=std::sqrt(z>20.f?z:std::log1p(std::exp(z)));
        adjusted[i]=unadjusted[i]+correction[i];
        if(!std::isfinite(adjusted[i]))throw std::runtime_error("nonfinite route");
    }
    std::partial_sort(ids.begin(),ids.begin()+chosen,ids.end(),[&](int i,int j){
        return adjusted[i]==adjusted[j]?i<j:adjusted[i]>adjusted[j];
    });
    Route r{};
    float total=0;
    for(int i=0;i<chosen;i++){r.id[i]=ids[i];total+=unadjusted[ids[i]];}
    for(int i=0;i<chosen;i++)r.scale[i]=unadjusted[ids[i]]*(1.5f/(total+1e-20f));
    return r;
}
inline float sum32(float* scratch){
    for(int n=16;n;n/=2)for(int i=0;i<n;++i)scratch[i]+=scratch[i+n];
    return scratch[0];
}
struct Router {
    std::vector<float> matrix;
    Scores correction{};
    Router(const Model& model,int layer):matrix(experts*hidden){
        std::string prefix="blk."+std::to_string(layer)+".glm_router.";
        auto load=[&](const char* field,void* target,size_t bytes){
            auto& w=model.weight(prefix+field);
            require(w.encoding==2 && w.count==1 && w.size==bytes,"router format");
            auto raw=model.load(w,0);
            require(raw.size()==bytes,"router bytes");
            memcpy(target,raw.data(),bytes);
        };
        load("weight",matrix.data(),matrix.size()*4);
        load("correction",correction.data(),sizeof(correction));
    }
    Scores project(const Vector& x)const{
        Scores logits;
        for(int e=0;e<experts;e++){
            float partial[32]={};
            auto w=matrix.data()+e*hidden;
            for(int k=0;k<hidden;k++)
                partial[k%32]=std::fma(w[k],expand(x[k]),partial[k%32]);
            logits[e]=sum32(partial);
        }
        return logits;
    }
};
// Native signed Q6 stream, one signed scale per 16 coefficients
// and a binary16 multiplier per 256. Keep the original bit count.
struct Matrix {
    bool q8=false,q5=false,native=false,bfloat=false;
    int rows,width;
    std::vector<u8> q,sc,f16,minimum,bias;
    Matrix(const Model& m,const std::string& key){
        const auto& w=m.weight(key);
        if(m.original.enabled()){
            require(w.rank==2 && w.shape[0]>0 && w.shape[0]<=129280 && w.shape[1]>0 &&
                    w.shape[1]<=32768 && w.shape[1]%256==0,"native projection geometry");
            native=true;
            rows=w.shape[0];width=w.shape[1];
            bfloat=m.original.load(key,rows,width,q,sc);
            return;
        }
        q5=w.encoding==7 && w.count==5;
        q8=w.encoding==6 && w.count==2;
        require(((w.encoding==1 && w.count==3) || q8 || q5) && w.rank==2 && w.shape[0]>0 && w.shape[0]<=129280 &&
                w.shape[1]>0 && w.shape[1]<=32768 && w.shape[1]%256==0,"Q6 geometry");
        rows=w.shape[0];width=w.shape[1];
        q=m.load(w,0);if(!q8)sc=m.load(w,1);f16=m.load(w,q8?1:2);
        size_t n=size_t(rows)*width;
        if(q8)require(q.size()==n && f16.size()==n/16,"Q8 planes");
        else if(q5){
            minimum=m.load(w,3);bias=m.load(w,4);
            require(q.size()==n*5/8 && sc.size()==n*6/256 && f16.size()==n/128 &&
                    minimum.size()==sc.size() && bias.size()==f16.size(),"Q5 planes");
        }
        else require(q.size()==n*3/4 && sc.size()==n/16 && f16.size()==n/128,"Q6 planes");
    }
    float value(size_t i)const{
        if(native){
            if(bfloat){
                u16 bits;
                memcpy(&bits,q.data()+2*i,2);
                return expand(bits);
            }
            unsigned code=q[i];
            int exponent=(code>>3)&15, fraction=code&7;
            int scale=int(sc[(i/width/32)*(width/32)+(i%width)/32])-127;
            float v=std::ldexp(float(fraction+(exponent?8:0)),scale+(exponent?exponent-10:-9));
            return (code&128)?-v:v;
        }
        if(q8){
            _Float16 d;
            memcpy(&d,f16.data()+2*(i/32),2);
            return float(d)*std::bit_cast<int8_t>(q[i]);
        }
        if(q5){
            auto pick=[](const u8* a,size_t pos,int bits){
                size_t b=pos*bits;
                unsigned v=a[b/8];
                if((b%8)+bits>8)v+=unsigned(a[b/8+1])<<8;
                return int((v>>(b%8))&((1u<<bits)-1));
            };
            _Float16 d,dm;
            memcpy(&d,f16.data()+2*(i/256),2);
            memcpy(&dm,bias.data()+2*(i/256),2);
            return float(d)*pick(sc.data(),i/32,6)*pick(q.data(),i,5)-float(dm)*pick(minimum.data(),i/32,6);
        }
        auto p=q.data()+(i/4)*3;
        unsigned word=p[0]+(unsigned(p[1])<<8)+(unsigned(p[2])<<16);
        int code=int(((word>>(6*(i&3)))&63)^32)-32;
        _Float16 d;
        memcpy(&d,f16.data()+2*(i/256),2);
        return float(d)*std::bit_cast<int8_t>(sc[i/16])*code;
    }
    float dot_row(int r,const u16* x,int from,int n)const{
        float lanes[32]={};
        for(int t=0;t<n;t+=256){
            for(int j=0;j<256;j++){
                int lane=native?((t+j)/8)%32:q8?((t+j)/32)%32:((t/256)%4)*8+(j/128)*4+((j/8)%4);
                float w=value(size_t(r)*width+from+t+j);
                lanes[lane]+=expand(x[t+j])*w;
            }
        }
        return sum32(lanes);
    }
};
struct Shared{
    Matrix gu,down;
    Shared(const Model& m,int layer):
        gu(m,"blk."+std::to_string(layer)+".ffn_gate_up_shexp.weight"),
        down(m,"blk."+std::to_string(layer)+".ffn_down_shexp.weight"){
        require(gu.rows==4*mid && gu.width==hidden && down.rows==hidden && down.width==2*mid,"shared geometry");
    }
    Vector evaluate(int r,const Vector& x,const float* lut)const{
        require(r==0 || r==1,"rank");
        int from=r?1280:0,n=r?1024:1280;
        u16 y[1280];
        for(int j=0;j<n;j++){
            u16 g=bf(gu.dot_row(j+from,x.data(),0,hidden));
            u16 u=bf(gu.dot_row(j+from+2*mid,x.data(),0,hidden));
            y[j]=activate(g,u,lut);
        }
        Vector z;
        for(int j=0;j<hidden;j++)z[j]=bf(down.dot_row(j,y,from,n));
        return z;
    }
};
inline Vector combine(const Route& route,const u16* const* results,const Vector& shared){
    Vector out;
    for(int c=0;c<hidden;c++){
        float sum=0;
        for(int i=0;i<chosen;i++)sum=std::fma(route.scale[i],expand(results[i][c]),sum);
        out[c]=bf(expand(bf(sum))+expand(shared[c]));
    }
    return out;
}
inline Vector merge(const Vector& a,const Vector& b){
    Vector y;
    for(int i=0;i<hidden;i++)y[i]=bf(expand(a[i])+expand(b[i]));
    return y;
}
}
