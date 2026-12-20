// The compact scales have a verified high nibble of 7. Each code
// therefore scales by 2^(-15..0). Keep the last four blocks of a
// down row on the general path, since their scales are uncompressed.
inline __m256 compact_exponent(__m128i lo){
    auto q=_mm256_cvtepu8_epi32(lo);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(q,_mm256_set1_epi32(111)),23));
}
inline __m256i compact_decrement(__m128i lo){
    auto v=_mm_sub_epi8(_mm_set1_epi8(60),_mm_slli_epi16(lo,2));
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(v),
        _mm256_setr_epi8(0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,
                         4,5,6,7,4,5,6,7,4,5,6,7,4,5,6,7));
}
template<bool fused,class Scale>
inline __m256 half_four(__m256 acc,__m256i packed,Scale scale,const float* x){
    auto idx=_mm256_and_si256(packed,_mm256_set1_epi8(15));
    __m256i h;
    if constexpr(fused){
        // FP16 high byte of 4 * |E2M1|. Saturating subtraction
        // handles zero and keeps even 0.5 * 4 * 2^-15 normal.
        auto m=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(
           _mm_setr_epi8(0,64,68,70,72,74,76,78,0,64,68,70,72,74,76,78)),idx);
        auto sign=_mm256_and_si256(_mm256_slli_epi16(idx,4),_mm256_set1_epi8(-128));
        h=_mm256_or_si256(_mm256_subs_epu8(m,scale),sign);
    }else{
        h=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(
           _mm_setr_epi8(0,60,64,66,68,70,72,74,-128,-68,-64,-62,-60,-58,-56,-54)),idx);
    }
    // Each 32-bit lane is one column across four blocks. Interleave
    // the low and high four blocks before widening each column.
    auto p=_mm256_permute4x64_epi64(h,0xd8);
    auto q=_mm256_shuffle_epi32(p,0xd8);
    auto even=_mm256_unpacklo_epi8(_mm256_setzero_si256(),q);
    auto odd=_mm256_unpackhi_epi8(_mm256_setzero_si256(),q);
    __m128i v[]={_mm256_castsi256_si128(even),_mm256_castsi256_si128(odd),
                 _mm256_extracti128_si256(even,1),_mm256_extracti128_si256(odd,1)};
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++){
        __m256 w=_mm256_cvtph_ps(v[j]);
        if constexpr(!fused)w=_mm256_mul_ps(w,scale);
        acc=_mm256_fmadd_ps(w,_mm256_load_ps(x+32*j),acc);
    }
    return acc;
}
