#pragma once
#include "moe.hpp"
#include "engram_storage.hpp"
#include <span>

namespace flash {
template<class T> std::vector<T> plain(const Model& model,const std::string& name,u32 fmt,size_t n){
    auto& weight=model.weight(name);
    require(weight.encoding==fmt && weight.count==1 && weight.size==n*sizeof(T),"plain tensor "+name);
    auto data=model.load(weight,0);
    require(data.size()==n*sizeof(T),"plain length "+name);
    std::vector<T> out(n);memcpy(out.data(),data.data(),data.size());return out;
}
class Engram{
public:
    static constexpr int heads=24,width=256;
    using Rows=std::array<int,heads>;
    using Embedding=std::array<u16,heads*width>;
private:
    const Model& model;
    const Weight& table;
    EngramStorage storage;
    std::vector<int> map;
    struct Spec {std::vector<int64_t> multiplier,size,offset;};
    Spec spec[2];
public:
    Engram(const Model& m):model(m),table(m.weight("per_layer_token_embd.weight")),
        map(plain<int>(m,"deepseek41.engram.token_map",0,129280)){
        if(m.compact())storage.open_path(m.engram_path.c_str());
        else{
            if(auto file=std::getenv("REDGUM_ENGRAM"))storage.open_path(file);
            require(table.encoding==3 && table.count==1 && table.rank==2 && table.shape[0]==768022850 &&
                    table.shape[1]==width && table.size==768022850ULL*width*2,"Engram table");
        }
        int64_t base=0;
        for(int i=0;i<2;++i){
            auto prefix=std::string(i?"blk.14.":"blk.1.")+"engram_";
            auto& s=spec[i];
            s.multiplier=plain<int64_t>(m,prefix+"mult",5,4);
            s.size=plain<int64_t>(m,prefix+"vsz",5,heads);
            s.offset=plain<int64_t>(m,prefix+"off",5,heads);
            for(int j=0;j<heads;j++){
                require(s.offset[j]==base && s.size[j]>0 && s.size[j]<=table.shape[0]-base,"Engram bounds");
                base+=s.size[j];
            }
        }
        require(base==table.shape[0],"Engram coverage");
    }
    void enable_vision(){map.at(129264)=map.at(2);}
    Rows address(int layer,std::span<const int> tokens)const{
        if((layer!=1 && layer!=14) || tokens.empty())throw std::invalid_argument("Engram request");
        const auto& s=spec[layer==14];
        Rows out;
        bool pad=false;
        u64 value=0;
        for(size_t i=0;i<4;i++){
            int id=(pad || i>=tokens.size())?map[2]:map.at(tokens[tokens.size()-1-i]);
            pad=id==map[2];
            value^=u64(id)*u64(s.multiplier[i]);
            if(i!=0)for(int h=(i-1)*8;h<int(i)*8;h++){
                auto rem=std::bit_cast<int64_t>(value)%s.size[h];
                if(rem<0)rem+=s.size[h];
                out[h]=int(rem+s.offset[h]);
            }
        }
        return out;
    }
    void read_head(int id,u16* dst)const{
        if(id<0 || id>=table.shape[0])throw std::out_of_range("Engram row");
        if(storage.enabled())storage.read_row(id,dst);
        else model.slice(table,0,u64(id)*width*2,dst,width*2);
    }
    void read(const Rows& ids,Embedding& result)const{
        for(int i=0;i<heads;i++)read_head(ids[i],result.data()+i*width);
    }
};
using Streams=std::array<Vector,4>;
struct EngramBlock{
    Matrix kv;
    std::vector<float> gate;
    EngramBlock(const Model& m,int layer):
        kv(m,"blk."+std::to_string(layer)+".engram_kv.weight"),
        gate(plain<float>(m,"blk."+std::to_string(layer)+".engram_gate.weight",2,4*hidden)){
        require(kv.rows==5*hidden && kv.width==24*256,"Engram projection");
    }
    void apply(Streams& h,const Engram::Embedding& x)const{
        std::vector<u16> keys(5*hidden);
        for(int i=0;i<5*hidden;i++)keys[i]=bf(kv.dot_row(i,x.data(),0,kv.width));
        for(int t=0;t<4;t++){
            float sqx=0,sqk=0,cross=0;
            for(int i=0;i<hidden;i++){
                float a=expand(h[t][i]),b=expand(keys[t*hidden+i]);
                sqx+=a*a;sqk+=b*b;cross+=a*gate[t*hidden+i]*b;
            }
            float sim=cross/std::sqrt(sqx/hidden+1e-20f)/std::sqrt(sqk/hidden+1e-20f)/std::sqrt(float(hidden));
            float arg=std::copysign(std::sqrt(std::max(1e-6f,std::abs(sim))),sim);
            float z=1.f/(1.f+std::exp(-arg));
            for(int i=0;i<hidden;i++)h[t][i]=bf(expand(h[t][i])+z*expand(keys[4*hidden+i]));
        }
    }
};
}
