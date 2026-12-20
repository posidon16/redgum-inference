#pragma once
#include "context_size.h"
#include "native_dense.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/stat.h>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>

namespace flash {
using u8=uint8_t; using u16=uint16_t; using u32=uint32_t; using u64=uint64_t;
inline void require(bool yes,const std::string& why){if(!yes)throw std::runtime_error(why);}
constexpr int layers=40, experts=384, chosen=6, hidden=5120, mid=1152;
constexpr int matrix_bytes=hidden*mid/32*17;
struct Plane{u64 off,bytes;};
struct Weight{
    u64 name,method,options;
    u32 encoding,rank;
    int64_t shape[6];
    int32_t layer,expert,slot;
    u32 count;
    u64 first,off,size,reserved[2];
};
static_assert(std::endian::native==std::endian::little && sizeof(Weight)==136);
struct Data {std::vector<u8> codes,scales;};
struct ExpertData {Data gu,down;};

// Little-endian DeepSeek 1214 checkpoints. RGM keeps the RAD v2 record
// layout and explicitly references the original dense and Engram sidecars.
// Offset reads keep the SSD-resident Engram outside the RAM allocation.
class Model {
    struct File {int fd;~File(){if(fd>=0)close(fd);}} file;
    const bool draft;
    u64 extent=0;
    std::vector<char> strings;
    std::vector<Plane> planes;
    std::vector<Weight> weights;
    std::unordered_map<std::string,size_t> names;
    std::string str(u64 id)const{
        require(id<strings.size(),"bad name offset");
        const char* s=strings.data()+id;
        auto* end=static_cast<const char*>(memchr(s,0,strings.size()-id));
        require(end,"unterminated name");
        return std::string(s,end);
    }
    template<class T> std::vector<T> read(u64 off,u64 n)const{
        require(off<=extent && n<=(extent-off)/sizeof(T),"checkpoint range");
        std::vector<T> out(n);
        for(size_t got=0;got<n*sizeof(T);){
            auto rc=pread(file.fd,reinterpret_cast<char*>(out.data())+got,n*sizeof(T)-got,off+got);
            if(rc<0 && errno==EINTR)continue;
            require(rc>0,"short checkpoint read");
            got+=rc;
        }
        return out;
    }
public:
    NativeDense original;
    std::filesystem::path engram_path;
    bool compact()const{return !engram_path.empty();}
    enum class Role { Target, DSpark };
    bool is_draft()const{return draft;}
    explicit Model(const char* path,Role role=Role::Target):
        file{open(path,O_RDONLY|O_CLOEXEC)},draft(role==Role::DSpark){
        struct stat st{};
        require(file.fd>=0 && !fstat(file.fd,&st) && S_ISREG(st.st_mode),"open model");
        extent=st.st_size;
        const auto h=read<u64>(0,30);
        if(!draft && !memcmp(h.data(),"RGM1214",8)){
            auto folder=std::filesystem::path(path).parent_path();
            engram_path=folder/"engram.rge";
            original.open_path((folder/"dense.rgd").c_str());
        }else if(!draft){
            if(auto overlay=std::getenv("REDGUM_DENSE"))original.open_path(overlay);
        }
        require((compact() || h[0]==0x0000000231444152ULL) && h[1]==extent,"checkpoint size or magic");
        require(h[8]<32u<<20 && h[10]<4096 && h[12]==(draft?854:31847) && h[14]==(draft?1622:compact()?62002:63981) && h[16]==(draft?3:8),"1214 header counts");
        strings=read<char>(h[7],h[8]);
        require(str(h[2])=="deepseek41","architecture");
        struct KV {u64 key;u32 kind,pad;u64 value;};
        std::unordered_map<std::string,u64> cfg;
        std::unordered_map<std::string,std::string> text;
        for(auto &k:read<KV>(h[9],h[10])){
            if(k.kind==1)cfg[str(k.key)]=k.value;
            else if(draft && k.kind==2 && str(k.key).starts_with("dspark_"))text[str(k.key)]=str(k.value);
        }
        if(draft)require(text["dspark_block_size"]=="5" && text["dspark_noise_token_id"]=="128799" &&
            text["dspark_target_layer_ids"]=="37 38 39" && text["dspark_markov_rank"]=="256" &&
            text["dspark_n_routed_experts"]=="128" && text["dspark_num_experts_per_tok"]=="3","DSpark configuration");
        require(cfg["n_layers"]==layers && cfg["n_embd"]==hidden && cfg["n_ff"]==2*mid &&
                cfg["n_expert"]==experts && cfg["n_expert_used"]==chosen && cfg["n_expert_shared"]==1 &&
                cfg["n_head"]==64 && cfg["n_vocab"]==129280 && cfg["n_ctx_train"]>=flash256::capacity,"model geometry");
        auto enc=read<u64>(h[15],h[16]*71);
        if(draft)for(int i=0;i<2;i++){
            const auto* desc=enc.data()+i*71;
            require(!memcmp(desc,"plain",6) && desc[6]==1 && desc[10]==(i?3:1) &&
                desc[11]==1 && desc[12]==1,"expected DSpark FP32 and BF16");
        }
        int mx=draft?2:4;
        const u64* fmt=enc.data()+mx*71;
        require(!memcmp(fmt,"affine",7) && fmt[6]==2 && fmt[10]==18 && fmt[11]==1 && fmt[12]==1 &&
                fmt[18]==21 && fmt[19]==1 && fmt[20]==32,"expected MXFP4 E2M1 and E8M0");
        weights=read<Weight>(h[11],h[12]);
        planes=read<Plane>(h[13],h[14]);
        require(h[21]<=extent && h[22]<=extent-h[21],"model blob range");
        unsigned external=0;
        for(size_t i=0;i<weights.size();++i){
            const auto& w=weights[i];
            require(names.emplace(str(w.name),i).second,"duplicate weight");
            if(compact() && !w.count){
                auto key=str(w.name);
                require(w.rank==2 && !w.first && !w.off && !w.size,"external weight range");
                if(key=="per_layer_token_embd.weight"){
                    require(w.encoding==9 && w.shape[0]==768022850 && w.shape[1]==256,"external Engram geometry");
                }else require(w.encoding==8 && original.matches(key,w.shape[0],w.shape[1]),"external dense "+key);
                external++;
                continue;
            }
            require(w.rank<=6 && w.count && w.first<planes.size() && w.count<=planes.size()-w.first &&
                    w.encoding<h[16] && w.off>=h[21] && w.off<=h[21]+h[22] && w.size<=h[21]+h[22]-w.off,"bad weight record");
            u64 prev=w.off;
            for(unsigned j=0;j<w.count;++j){
                auto p=planes[w.first+j];
                require(p.off>=prev && p.off<=w.off+w.size && p.bytes<=w.off+w.size-p.off,"plane range");
                prev=p.off+p.bytes;
            }
        }
        require(!compact() || external==565,"external matrix count");
        for(int l=draft?40:0;l<(draft?43:layers);l++)for(int e=0;e<(draft?128:experts);e++)for(int s=0;s<2;s++){
            auto& w=expert(l,e,s);
            auto elems=u64(hidden)*mid*(s?2:4);
            require(w.layer==l && w.expert==e && w.slot==s && w.encoding==u32(mx) && w.rank==2 &&
                    w.shape[0]==(s?hidden:4*mid) && w.shape[1]==(s?2*mid:hidden) && w.count==2 &&
                    planes[w.first].bytes==elems/2 && planes[w.first+1].bytes==elems/32,"invalid routed expert");
        }
    }
    Model(const Model&)=delete;
    const Weight& weight(const std::string& key)const{return weights.at(names.at(key));}
    const Weight& expert(int l,int id,int slot)const{
        require((draft ? l>=40 && l<43 && id>=0 && id<128 : l>=0 && l<layers && id>=0 && id<experts)
                && (slot==0||slot==1),"expert coordinates");
        return weight("blk."+std::to_string(l)+(slot?".ffn_down_exps.":".ffn_gate_up_exps.")+std::to_string(id)+".weight");
    }
    u64 bytes(const Weight& w,unsigned part)const{
        require(part<w.count,"bad part");return planes.at(w.first+part).bytes;
    }
    std::vector<u8> load(const Weight& w,unsigned part)const{
        require(part<w.count,"bad part"); auto p=planes.at(w.first+part);return read<u8>(p.off,p.bytes);
    }
    void slice(const Weight& w,unsigned part,u64 offset,void* dst,size_t bytes)const{
        if(part>=w.count)throw std::out_of_range("plane number");
        auto p=planes.at(w.first+part);
        if(offset>p.bytes || bytes>p.bytes-offset)throw std::out_of_range("plane offset");
        for(size_t at=0;at<bytes;){
            auto n=pread(file.fd,static_cast<char*>(dst)+at,bytes-at,p.off+offset+at);
            if(n<0 && errno==EINTR)continue;
            if(n<=0)throw std::runtime_error("weight read error");
            at+=n;
        }
    }
    ExpertData fetch(int l,int e)const{
        auto pair=[&](int s){auto& w=expert(l,e,s);return Data{load(w,0),load(w,1)};};
        return {pair(0),pair(1)};
    }
    void random_access()const{
        // This descriptor serves sparse Engram row reads after loading.
        // The checkpoint contents and the separate direct I/O fd stay intact.
        require(posix_fadvise(file.fd,0,0,POSIX_FADV_RANDOM)==0,"random read advice");
    }
    void release_cache()const{
        require(posix_fadvise(file.fd,0,0,POSIX_FADV_DONTNEED)==0,"checkpoint cache advice");
    }
    int direct_descriptor()const{
        auto path="/proc/self/fd/"+std::to_string(file.fd);
        int fd=open(path.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);
        require(fd>=0,"O_DIRECT on checkpoint");return fd;
    }
    u64 expert_offset(int l,int e)const{
        auto& a=expert(l,e,0);auto& b=expert(l,e,1);
        auto p=planes[a.first],q=planes[a.first+1],r=planes[b.first],s=planes[b.first+1];
        require(!(p.off%4096) && p.off+p.bytes==q.off && q.off+q.bytes==r.off &&
            r.off+r.bytes==s.off && s.off+s.bytes-p.off==6*matrix_bytes,"contiguous expert");
        return p.off;
    }
    size_t tensors()const{return weights.size();}
};
}
