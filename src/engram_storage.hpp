#pragma once
#include "model.hpp"
#include <cmath>
#include <cerrno>

namespace flash {
// Self-contained read-only Engram sidecar. Two independently padded
// partitions allow recovery on either side of the original layer join.
class EngramStorage {
public:
    static constexpr uint64_t layer1=384006168,layer14=384016682;
    static constexpr size_t width=256,group=32,bytes=width+width/group;
    enum Packing : uint64_t { Interleaved=0, Paged=15, Separate=16 };
    static constexpr uint64_t size(uint64_t n,Packing mode){
        return mode==Paged ? (n+14)/15*4096 : n*bytes;
    }
    // The 1214 release spans just these eight E8M0 scales. They are
    // preserved verbatim. Keep all scaled BF16 lookup tables in 4 KiB.
    struct Decoder {
        alignas(64) u16 lut[8][256];
        Decoder(){
            for(int e=0;e<8;e++)for(int i=0;i<256;i++){
                int exp=(i>>3)&15, f=i&7;
                int mantissa=(exp?8:0)+f;
                float v=std::ldexp(float(mantissa),116+e-127+(exp?exp-10:-9));
                lut[e][i]=((i&127)==127)?0x7fc0:std::bit_cast<u32>((i&128)?-v:v)>>16;
            }
        }
        void operator()(const u8* values,const u8* scales,u16* out)const{
            for(int b=0;b<8;b++){
                unsigned index=unsigned(scales[b])-116;
                if(index>=8)throw std::runtime_error("Engram scale outside 1214 range");
                const auto* row=lut[index];
                for(int i=0;i<32;i++)out[32*b+i]=row[values[32*b+i]];
            }
        }
    };
private:
    struct File {
        int fd=-1;
        ~File(){if(fd>=0)close(fd);}
    } file;
    Packing mode=Paged;
    uint64_t first=0,second=0,cut=0;
    Decoder decode;
    void read_at(void* dst,size_t n,uint64_t offset)const{
        auto ptr=static_cast<u8*>(dst);
        while(n){
            auto got=pread(file.fd,ptr,n,offset);
            if(got<0 && errno==EINTR)continue;
            if(got<=0)throw std::runtime_error("short Engram read");
            offset+=got;ptr+=got;n-=got;
        }
    }
public:
    EngramStorage()=default;
    EngramStorage(const EngramStorage&)=delete;
    void open_path(const char* path,uint64_t a=layer1,uint64_t b=layer14){
        require(file.fd==-1 && a && a<=layer1 && b<=layer14,"Engram geometry");
        file.fd=open(path,O_RDONLY|O_CLOEXEC);
        struct stat st{};
        require(file.fd>=0 && !fstat(file.fd,&st) && S_ISREG(st.st_mode),"open native Engram");
        struct {char magic[8];uint64_t version,packing,n1,n2,extent;} h;
        read_at(&h,sizeof(h),0);
        require(!memcmp(h.magic,"RGE1214",8) && h.version==1 &&
                (h.packing==Paged || h.packing==Interleaved || h.packing==Separate) &&
                h.n1==a && h.n2==b,"unexpected Engram header");
        mode=Packing(h.packing);
        first=a;second=b;cut=4096+size(first,mode);
        require(h.extent==uint64_t(st.st_size) && h.extent==cut+size(second,mode),
                "unexpected Engram extent");
        require(!posix_fadvise(file.fd,0,0,POSIX_FADV_RANDOM),"Engram random read advice");
    }
    bool enabled()const{return file.fd>=0;}
    void release_cache()const{
        require(!posix_fadvise(file.fd,0,0,POSIX_FADV_DONTNEED),"Engram cache release");
    }
    void read_row(uint64_t id,u16* dst)const{
        if(id>=first+second)throw std::out_of_range("native Engram row");
        const bool high=id>=first;
        const uint64_t row=high?id-first:id;
        const uint64_t base=high?cut:4096;
        alignas(64) u8 raw[bytes];
        if(mode==Separate){
            read_at(raw,256,base+row*256);
            read_at(raw+256,8,base+(high?second:first)*256+row*8);
        }else{
            uint64_t offset=mode==Paged ? (row/15)*4096+(row%15)*bytes : row*bytes;
            read_at(raw,bytes,base+offset);
        }
        decode(raw,raw+width,dst);
    }
};
}
