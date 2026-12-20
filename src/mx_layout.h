#pragma once
// File format always uses native E2M1 with the original E8M0 scale byte.
// The optional in-memory representation packs pairs of exponents after
// checking their common high nibble. Keep the 4-block tail verbatim.
namespace mx {
#ifdef FLASH_PACK_SCALES
inline constexpr bool packed=true;
#else
inline constexpr bool packed=false;
#endif
template<bool tight> struct Layout {
    static constexpr int scales=tight?16:32;
    static constexpr int tile=512+scales;
    static constexpr int gate=5*tile;
    static constexpr int down=tile+68;
    static constexpr int matrix=gate*1152;
    static constexpr int unit=2*matrix+5120*down;
};
using Raw=Layout<false>;
using Active=Layout<packed>;
static_assert(Raw::unit==9400320 && Layout<true>::unit==9134080 && Active::unit%4096==0);
}
