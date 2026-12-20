# Native 1214 candidate for dual R9700s. Use core.rgm, 28 workers and
# 2384 hot expert slots. The existing v0.1 profile remains independent.
source "$(dirname "${BASH_SOURCE[0]}")/dual-r9700.sh"
export DS_SPARK_PROJECTION=5
export DS_STAGGER_ARM_AFTER_ATTN=1
export DS_SPINS=32 DS_DECODE_HINT_SPINS=2048 DS_WIDE_WAIT=2048
