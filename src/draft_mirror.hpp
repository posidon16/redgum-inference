#pragma once
#include "draft.hpp"
#include <sys/mman.h>

namespace flash::spark {
// Clean file-backed pages hold the exact bytes needed to repopulate
// borrowed draft memory after a prompt. Every startup checks the mirror
// against a fresh lossless pack of the original MXFP4 experts.
class Mirror {
    static constexpr size_t bytes=routed_bytes;
    static constexpr const char* name="build/cache/dspark-1214-v1.packed";
    struct File{int fd=-1;~File(){if(fd>=0)close(fd);}} file,stream;
    char temp[64]="build/cache/dspark-new-XXXXXX";
    bool fresh=false,ready=false;
    size_t written[2]{};
    u8* base=nullptr;
public:
    Mirror(const Mirror&)=delete;
    Mirror(){
        file.fd=open(name,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        if(file.fd<0 && errno==ENOENT){
            file.fd=mkostemp(temp,O_CLOEXEC);
            require(file.fd>=0,"create packed draft mirror");
            if(posix_fallocate(file.fd,0,bytes)){
                unlink(temp);throw std::runtime_error("draft mirror allocation");
            }
            fresh=true;
        }
        struct stat st{};
        require(file.fd>=0 && !fstat(file.fd,&st) && S_ISREG(st.st_mode) &&
            st.st_size==off_t(bytes),"packed draft extent");
        void* p=mmap(nullptr,bytes,PROT_READ|(fresh?PROT_WRITE:0),fresh?MAP_SHARED:MAP_PRIVATE,file.fd,0);
        if(p==MAP_FAILED){
            if(fresh)unlink(temp);
            throw std::runtime_error("packed draft mapping");
        }
        base=static_cast<u8*>(p);
    }
    ~Mirror(){
        if(base)munmap(base,bytes);
        if(fresh)unlink(temp);
    }
    void check(int rank,size_t offset,const u8* data,size_t n){
        require(!ready && (rank==0 || rank==1) && offset==written[rank] &&
                offset<=bytes/2 && n<=bytes/2-offset,"draft mirror bounds");
        auto p=base+rank*(bytes/2)+offset;
        if(fresh)memcpy(p,data,n);
        require(!memcmp(p,data,n),"draft mirror differs from native weights");
        written[rank]+=n;
    }
    void seal(){
        require(!ready && written[0]==bytes/2 && written[1]==bytes/2,"partial draft mirror");
        if(fresh){
            require(!fdatasync(file.fd) && !mprotect(base,bytes,PROT_READ) &&
                 !fchmod(file.fd,0400) && !link(temp,name),"publish packed draft mirror");
            require(!unlink(temp),"release draft temporary name");
            fresh=false;
        }
        // The source is already resident on both GPUs. Release these
        // file pages before loading the main experts. Restore from the
        // same inode through direct I/O so pages cannot build up again.
        auto path="/proc/self/fd/"+std::to_string(file.fd);
        stream.fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_DIRECT);
        require(stream.fd>=0,"open draft mirror for direct reads");
        require(!munmap(base,bytes),"unmap packed draft");
        base=nullptr;
        require(!posix_fadvise(file.fd,0,0,POSIX_FADV_DONTNEED),"release packed draft cache");
        ready=true;
    }
    void read(int rank,size_t off,u8* dest,size_t n)const{
        require(ready && (rank==0 || rank==1) && off<=bytes/2 && n<=bytes/2-off &&
            n%4096==0 && off%4096==0 && uintptr_t(dest)%4096==0,"draft restore span");
        for(size_t i=0;i<n;){
            auto m=pread(stream.fd,dest+i,n-i,rank*(bytes/2)+off+i);
            if(m<0 && errno==EINTR)continue;
            require(m>0 && !(m%512),"draft direct read failed");
            i+=m;
        }
    }
};
}
