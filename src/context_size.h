#pragma once
namespace flash256 {
inline constexpr int capacity=262144;
inline constexpr int mask_words=capacity/(8*8);
static_assert(capacity%128==0 && mask_words==4096);
}
