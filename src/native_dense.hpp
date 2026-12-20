#pragma once
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace flash {
// Original 1214 projections. Each E8M0 scale belongs to a 32 x 32
// weight tile. Engram rows use a different, 1 x 32 layout.
class NativeDense {
    struct Entry {
        char name[64];
        uint32_t rows,cols;
        uint64_t offset,bytes;
    };
    static_assert(sizeof(Entry)==88);
    std::unordered_map<std::string,Entry> entries;
    struct File {
        int fd=-1;
        ~File(){if(fd>=0)close(fd);}
    } file;
    struct Mapping {
        void* ptr=MAP_FAILED;
        size_t bytes=0;
        ~Mapping(){if(ptr!=MAP_FAILED)munmap(ptr,bytes);}
    } tokens;
    static void check(bool ok,const std::string& msg){
        if(!ok)throw std::runtime_error("native dense: "+msg);
    }
    void read(uint64_t offset,void* target,size_t size)const{
        auto p=static_cast<uint8_t*>(target);
        while(size){
            auto n=pread(file.fd,p,size,offset);
            if(n<0 && errno==EINTR)continue;
            check(n>0,"short read");
            size-=n;p+=n;offset+=n;
        }
    }
public:
    NativeDense()=default;
    NativeDense(const NativeDense&)=delete;
    void open_path(const char* path){
        check(file.fd==-1,"already open");
        file.fd=open(path,O_RDONLY|O_CLOEXEC);
        struct stat st{};
        check(file.fd>=0 && !fstat(file.fd,&st) && S_ISREG(st.st_mode),"input file");
        struct {char magic[8];uint64_t size,count;} h;
        read(0,&h,sizeof(h));
        check(!memcmp(h.magic,"RGD1214",8) && h.size==uint64_t(st.st_size) && h.count==564,
              "unexpected index");
        uint64_t pos=65536;
        for(unsigned i=0;i<h.count;i++){
            Entry e;
            read(sizeof(h)+sizeof(e)*i,&e,sizeof(e));
            check(!e.name[63] && e.rows>0 && e.rows<=129280 && e.cols>0 && e.cols<=32768 &&
                  e.rows%32==0 && e.cols%32==0,"matrix shape");
            std::string key=e.name;
            bool bf=key=="output.weight" || key=="token_embd.weight";
            uint64_t n=uint64_t(e.rows)*e.cols;
            check(e.offset==pos && e.bytes==(bf?2*n:n+n/1024) && entries.emplace(key,e).second,
                  "invalid extent "+key);
            pos+=e.bytes;
        }
        check(pos==h.size,"incomplete dense file");
        const auto& emb=entries.at("token_embd.weight");
        check(emb.rows==129280 && emb.cols==5120 && emb.offset==65536,"embedding geometry");
        // Keep the BF16 vocabulary reclaimable under memory pressure. It
        // costs 1.23 GiB if held in an anonymous buffer for the whole run.
        tokens.bytes=emb.bytes;
        tokens.ptr=mmap(nullptr,emb.bytes,PROT_READ,MAP_PRIVATE|MAP_POPULATE,file.fd,emb.offset);
        check(tokens.ptr!=MAP_FAILED,"map BF16 embeddings");
    }
    bool matches(const std::string& name,int64_t rows,int64_t cols)const{
        auto it=entries.find(name);
        return it!=entries.end() && it->second.rows==rows && it->second.cols==cols;
    }
    bool enabled()const{return file.fd>=0;}
    const uint16_t* embedding()const{
        check(tokens.ptr!=MAP_FAILED,"missing native vocabulary");
        return static_cast<const uint16_t*>(tokens.ptr);
    }
    bool load(const std::string& key,int rows,int cols,std::vector<uint8_t>& data,
              std::vector<uint8_t>& scales)const{
        const auto& e=entries.at(key);
        check(e.rows==uint32_t(rows) && e.cols==uint32_t(cols),"unexpected dimensions "+key);
        size_t n=size_t(rows)*cols;
        bool bf=e.bytes==2*n;
        data.resize(bf?2*n:n);
        read(e.offset,data.data(),data.size());
        if(!bf){
            scales.resize(n/1024);
            read(e.offset+n,scales.data(),scales.size());
            for(auto scale:scales)if(!scale || scale==255)throw std::runtime_error("invalid 1214 scale "+key);
        }
        return bf;
    }
};
}
