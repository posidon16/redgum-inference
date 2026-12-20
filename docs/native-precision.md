# Redgum native precision for DeepSeek V4.1 Flash 1214

This is a local development record for the two R9700s. The reference release is
[v0.1 at d61255f](https://github.com/posidon16/redgum-inference/tree/d61255f).
Its [conversion instructions](conversion.md), original recipes and
[vision measurements](vision-results.md) are preserved.

## What changes

The 1214 checkpoint has several native weight types. The dense sidecar keeps
the original BF16 vocabulary and language head, plus E4M3 projections and their
E8M0 scales. Every 32 by 32 tile shares a scale. This includes both shared
expert matrices and the projection that mixes Engram features into the
residual stream. Engram embeddings use one scale per 32 adjacent elements in
a row. The 15,360 routed experts retain their MXFP4 codes and original scales.
Each token still selects six of 384 experts in each of 40 layers.

A wave on gfx1201 expands adjacent E4M3 values with the OCP FP8 conversion
instruction, applies the power-of-two scale and accumulates products in FP32.
Speculative verification shares each set of decoded weights across active
positions. The two GPUs can split the 25,600-row Engram projection. During
prefill the engine expands a tile into BF16 for its existing matrix kernels.
The BF16 vocabulary is file-backed, so the OS can reclaim cold pages under
memory pressure. The language head uses the original BF16 values in both
target and draft scoring.

These statements describe stored weights and particular operations. BF16
activations, accumulation order, attention and speculative generation still
matter when comparing outputs with another implementation.

## Planned storage

| File | Contents | GiB |
|---|---|---:|
| `core.rgm` | MXFP4 routed experts, plain tensors and metadata | 269.516 |
| `dense.rgd` | 564 original matrices with shape and byte offsets | 8.800 |
| `engram.rge` | Two MXFP8 embedding tables, 15 rows per page | 195.318 |
| Main model | Sum of the three file lengths | 473.634 |

The old main checkpoint occupies 641.868 GiB. Its BF16 Engram plane alone
accounts for 366.222 GiB. Both totals exclude the draft, vision, tokenizer,
temporary inputs, migration records and runtime caches. A small host-side
journal records which data is safe to reuse after an interruption.

## Fresh control measurements on 20 December 2026

We kept the v0.1 weights, vision encoder, DSpark, 262,144 positions, 2,464
expert slots and 28 configured workers. We used the same
[benchmark protocol](end-to-end.md) with two blocks of five alternating prompt
pairs. The service had swap disabled. A local guard change checks the service
cgroup before treating unrelated system swap activity as worker swap. The
12 GiB host reserve and NVMe thermal checks remain active.

| Metric | First pass | Second pass | Pooled | Target |
|---|---:|---:|---:|---:|
| Mixed decode, tokens/s | 59.16 | 59.37 | 59.27 | ≥60 |
| Uncached code, tokens/s | 1,254.01 | 1,261.73 | 1,257.86 | ≥1,250 |
| Uncached tool prompt, tokens/s | 1,312.36 | 1,321.48 | 1,316.90 | ≥1,300 |
| Average logical cores in mixed suite | 15.23 | 15.30 | 15.27 | ≤16 |
| Worker physical reads in mixed suite, GiB | 12.62 | 8.64 | 21.26 total | Measure |

Each mixed pass timed 12,957 tokens after first output. All 35 answers,
stop reasons and token counts matched between passes. The six separate quality
checks passed. The first 9,024-position prompt after loading ran at 926.69
tokens/s. The prompt averages exclude the opening request of each block.
Prefix reuse was disabled. The OS page cache was allowed to warm between runs,
which explains why even uncached prompts can produce different storage traffic.
The SSD sensor read 66.85 °C at the end of the second mixed pass.

| Local adapter, warm | Requests | Median ms | P95 ms | Median target |
|---|---:|---:|---:|---:|
| New chat | 40 | 183.22 | 295.70 | ≤200 |
| Follow-up | 48 | 209.05 | 282.52 | ≤250 |
| Resume after switching away | 8 | 205.93 | 246.46 | Measure |

These are wall times to the first nonblank text or tool call. Each of four
fixed and four varied conversations included a separate resumption check.
The varied new chats had a median of 220.82 ms, versus 155.77 ms for the
fixed chats. Prompt composition affects the result.

## Engram layout experiment

Each of the three layouts reproduced all 1,966,080 sampled BF16 rows,
983,040 from each layer. The I/O test requests 196,608 random rows with
replacement from that sample after asking Linux to evict its pages. It
reports physical reads charged to the process and wall time per lookup.

| 12 readers | Physical MiB | Rows/s | P95 µs |
|---|---:|---:|---:|
| BF16 control paired with paged MXFP8 | 528.44 | 147,873 | 177.13 |
| 15 interleaved rows per 4 KiB page | 397.05 | 289,258 | 98.72 |
| Tightly packed 264-byte rows | 399.16 | 280,702 | 106.26 |
| Separate code and scale planes | 398.10 | 272,735 | 107.25 |

The page layout spends 136 padding bytes per page to avoid split reads. Every
lookup uses a single pread and the 4 KiB CPU lookup table covers all eight
observed scale values. The first random pass read about 25% fewer bytes on
this limited sample. With 24 readers the tightly packed layouts had higher
peak throughput in this trial. Page cache pressure and concurrent compilation
varied between trials. Full-model traffic and end-to-end throughput are the
decision criteria. A cold lookup can still require a whole 4 KiB SSD read.

## Source recovery and verification

The local input was a single v0.1 RAD file. The [recovery tool](../tools/conversion/recover.py)
downloaded 84 ranges totaling 15.659 GiB from the pinned Hugging Face revision.
For the routed experts, [reassembly](../tools/conversion/reassemble.py) reads
the existing MXFP4 planes in upstream tensor order. For Engram, it combines
the original E8M0 scales with the BF16 plane and recovers each E4M3 code.
A changed sign bit on zero would fail the full digest check.

* All 44 reconstructed main shards, numbers 2 through 43 plus 47 and 48,
  matched the pinned SHA-256 values. The Engram shards took 597 and 565
  seconds respectively. These checks ran while the control service was up.
* We built and read back all 564 dense matrices, then checked the resulting
  file against its index and per-matrix digests. Scale bytes span 108 to 121.
* The [plain tensor audit](../tools/conversion/audit.py) reproduced all 562
  retained main tensors and all 86 plain DSpark tensors from their sources.
  This covers eight indexer projections and 43 draft projections stored as
  exact BF16 expansions. The audit verifies the three original draft shard
  digests. The [vision package](vision.md) is separate.
* On each R9700 the [synthetic checks](../tests/native_dense.cpp) compared
  native expansion and one through six verification rows to CPU references.
  Fused attention inputs, shared gates and both halves of the complete
  Engram projection matched separate GPU projections bit for bit.
* A scratch conversion exercised interrupted writes, rejection of corrupted
  output, restart and release of verified pages. A temporary transition
  reader also passed 720,000 concurrent random comparisons followed by
  122,880 sequential comparisons while the scratch source was retired.

Full-shard hashes establish source identity. They do not measure model
quality, inference performance or the correctness of all runtime operations.
