#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace redgum::vision {
using B = uint16_t;
constexpr size_t workspace_bytes = 256u << 20;
constexpr size_t header_bytes = 31432;
constexpr size_t weight_bytes = 970598400;
constexpr size_t marker_offset = 970506240;
constexpr size_t routing_offset = 970536960;
constexpr int span(int h, int w) { return 2 + ((h+2)/3) * (1+(w+2)/3); }
using Trace = void (*)(int, const B*, size_t, hipStream_t);
// weights points to the verified tensor payload, after the safetensors header.
// scratch is borrowed until the final device-to-host copy completes.
void encode(const uint8_t* weights, void* scratch, const B* pixels, int h, int w,
            B* output, hipStream_t stream, Trace trace = nullptr);
}
