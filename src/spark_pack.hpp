#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace flash::spark {
// The draft checkpoint stores the exact BF16 expansion of E4M3 tiles.
// Recover a power of two that represents the entire tile. Multiple scales
// may work. Never round a coefficient or lose the sign of a zero.
inline std::vector<uint8_t> pack_projection(std::span<const uint16_t> values,int k){
    if(k<=0 || k%32 || values.empty() || values.size()%(32*k))
        throw std::invalid_argument("draft projection geometry");
    constexpr auto inverse=[]{
        std::array<uint8_t,18*128> codes{};
        for(int i=1;i<=126;i++){
            // Offset in positive BF16 bit patterns relative to 2^-9.
            int index;
            if(i<8){
                int e=i<2?0:i<4?1:2;
                index=e*128+((i-(1<<e))<<(7-e));
            }else index=((i>>3)+2)*128+16*(i&7);
            codes[index]=i;
        }
        return codes;
    }();
    const size_t size=values.size();
    std::vector<uint8_t> packed(size+size/1024);
    for(size_t base=0;base<size;base+=32*k)for(int col=0;col<k;col+=32){
        unsigned peak=0;
        for(int r=0;r<32;r++)for(int j=0;j<32;j++)
            peak=std::max(peak,values[base+r*k+col+j]&0x7fffu);
        // E4M3 maximum 448 = 1.75 * 2^8. Require normal BF16 results.
        int scale=peak?int(peak>>7)-8+((peak&127)>96):127;
        if(scale<10 || scale>246)throw std::runtime_error("draft projection scale");
        packed[size+base/1024+col/32]=scale;
        for(int r=0;r<32;r++)for(int j=0;j<32;j++){
            size_t index=base+r*k+col+j;
            uint16_t v=values[index];
            unsigned mag=v&32767;
            unsigned key=mag-((scale-9)<<7);
            unsigned c=key<inverse.size()?inverse[key]:0;
            if(mag && !c)throw std::runtime_error("inexact draft projection");
            packed[index]=(v>>8&128)|c;
        }
    }
    return packed;
}
}
