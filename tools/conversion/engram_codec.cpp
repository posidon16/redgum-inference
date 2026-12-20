// Reconstruct E4M3 source bytes from the exact BF16 expansion and official
// per-group E8M0 scales. Reject nonrepresentable inputs. Validation also
// requires matching the upstream file digest, including the original header.
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
struct Tables {
    std::array<int16_t,65536> inverse;
    Tables() {
        inverse.fill(-1);
        for(int code=1;code<127;code++){
            int e=code>>3, m=code&7;
            float v=e ? std::ldexp(float(8+m),e-10) : std::ldexp(float(m),-9);
            int bits=std::bit_cast<uint32_t>(v)>>16;
            inverse[(bits-127*128)&65535]=int16_t(code);
        }
    }
};
const Tables lut;
}

extern "C" int recover_codes(const uint16_t* input,const uint8_t* scales,uint8_t* codes,
                              size_t groups) {
    int failed=0;
    #pragma omp parallel for reduction(|:failed) schedule(static)
    for(size_t g=0;g<groups;g++){
        auto scale=scales[g];
        if(scale>245 || scale<11) {
            // Only zeros can be accepted here. Extreme exponents could lead
            // to ambiguous subnormal encodings. Defer those to the source.
            for(int i=0;i<32;i++){
                auto a=input[32*g+i];
                if(a&32767)failed=-1;
                codes[32*g+i]=uint8_t((a>>8)&128);
            }
            continue;
        }
        for(int i=0;i<32;i++){
            auto a=input[32*g+i];
            int v=a&32767;
            int code=v ? lut.inverse[(v-128*scale)&65535] : 0;
            failed|=code;
            codes[32*g+i]=uint8_t(code|((a>>8)&128));
        }
    }
    return failed<0 || (failed&~127)!=0;
}
