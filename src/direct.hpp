#pragma once
#include "model.hpp"
#include <cstdlib>
#include <memory>
#include <span>

namespace flash {
struct Direct {
    struct Pair{std::span<const u8> codes,scales;};
    struct Sample{Pair gu,down;};
    static constexpr size_t bytes=6*matrix_bytes;
    const Model& m;
    int fd=-1;
    std::unique_ptr<u8,decltype(&free)> buf{nullptr,free};
    int count;
    Direct(const Model& m,int n):m(m),count(n){
        require(n>0 && n<=64,"read batch");
        static_assert(bytes%4096==0);
        buf.reset((u8*)std::aligned_alloc(4096,n*bytes));
        require(buf!=nullptr,"direct staging memory");
        fd=m.direct_descriptor();
    }
    ~Direct(){if(fd>=0)close(fd);}
    Sample read(int i,int l,int e)const{
        require(i>=0 && i<count,"direct read slot");
        auto off=m.expert_offset(l,e);
        u8* base=buf.get()+bytes*i;
        for(size_t at=0;at<bytes;){
            ssize_t n=pread(fd,base+at,bytes-at,off+at);
            if(n<0 && errno==EINTR)continue;
            require(n>0 && !(n%512),"unaligned or failed direct read");
            at+=n;
        }
        constexpr size_t cols=hidden*mid;
        u8* down=base+4*matrix_bytes;
        return {{{base,2*cols},{base+2*cols,cols/8}},{{down,cols},{down+cols,cols/16}}};
    }
};
}

