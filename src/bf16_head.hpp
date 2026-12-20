#pragma once
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace flash {
// Reversible GPU representation of the original BF16 head. Most values
// have one of fifteen exponents. Retain the sign and all seven fraction
// bits in one byte. A sixteenth exponent code indexes the exact 16-bit
// value in a per-row exception table. The file always holds plain BF16.
struct PackedHead {
    static constexpr unsigned width=5120, stride=7680, capacity=32;
    std::vector<uint8_t> data;
    std::vector<uint16_t> exceptions;
    bool encode(std::span<const uint8_t> input){
        if(input.empty() || input.size()%(2*width))throw std::invalid_argument("BF16 vocabulary extent");
        const size_t rows=input.size()/(2*width);
        data.assign(rows*stride,0);
        exceptions.assign(rows*capacity,0);
        for(size_t row=0;row<rows;row++){
            unsigned next=0;
            for(unsigned j=0;j<width;j++){
                uint16_t value;
                std::memcpy(&value,input.data()+2*(row*width+j),2);
                unsigned exponent=((value>>7)&255u)-112;
                uint8_t code=(value&127)|((value>>8)&128);
                if(exponent>=15){
                    if(next==capacity)return false;
                    exceptions[row*capacity+next]=value;
                    exponent=15;
                    code=next++;
                }
                auto* block=data.data()+row*stride+(j/256)*384;
                block[j%256]=code;
                block[256+(j%256)/2]|=exponent<<(4*(j&1));
            }
        }
        return true;
    }
    void verify(std::span<const uint8_t> input)const{
        if(input.size()%(2*width) || input.size()/(2*width)*stride!=data.size())
            throw std::runtime_error("BF16 verification geometry");
        for(size_t i=0;i<input.size()/2;i++){
            auto p=data.data()+(i/256)*384;
            unsigned code=p[i%256],e=(p[256+(i%256)/2]>>(4*(i&1)))&15;
            if(e==15 && code>=capacity)throw std::runtime_error("BF16 exception index");
            uint16_t actual=e==15?exceptions.at((i/width)*capacity+code):
                uint16_t(((code&128)<<8)|((112+e)<<7)|(code&127));
            if((actual&255)!=input[2*i] || (actual>>8)!=input[2*i+1])
                throw std::runtime_error("BF16 vocabulary round trip");
        }
    }
};
}
