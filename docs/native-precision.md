# Redgum native precision for DeepSeek V4.1 Flash 1214

This guide covers the v0.2.0 migration and benchmarks on two R9700s. We compare against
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

## Verified storage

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

The new main model occupies 168.23 GiB less disk space. The table alone
shrank by 46.67%. The primary conversion took about 66 minutes, including
28 minutes for Engram. A second streaming check covered all 768,022,850
rows with their scales, all 564 dense matrices, the 562 retained tensors
and all 15,360 experts. The loader also checked each direct I/O offset.
After confirming the new files, we reclaimed the remaining duplicate
expert storage. The comparison setup retains about 6.7 GiB of legacy
data and reuses the verified native expert and Engram files. That subset
cannot run in the original unmodified v0.1 loader by itself.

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

## Reproducing the migration

These commands assume the v0.1 RAD, pinned header directory, tokenizer,
recipes and draft inputs from [conversion](conversion.md). Use Bash on Linux
with Python 3.11 or later, NumPy, a C++20 compiler and OpenMP. Set `OLD` to
the original main RAD and `DRAFT` to the DSpark RAD. Set `RECIPES` to the
folder containing `sources.jsonl`, `dspark.jsonl` and `engram.safetensors`.
Set `DRAFT_INPUTS` to the original draft shards. `SENSOR` is the model
drive's temperature file in millidegrees Celsius. Put `WORK` and `OUT`
on the model SSD. Use empty, separate directories for the first run.

If you used the [README build commands](../README.md#prepare-the-model),
keep the virtual environment active and `REDGUM_DIR` set. The batch converter
removes temporary mappings and finished downloads. The following commands
regenerate the mappings and fetch the three draft shards for the audit
(7.39 GiB if absent). Main weight recovery later downloads another 15.66 GiB.
Set `SENSOR` to the temperature file for your model drive before proceeding.

```bash
set -euo pipefail
export OLD="$REDGUM_DIR/main.rad" DRAFT="$REDGUM_DIR/draft.rad"
export HEADERS="$REDGUM_DIR/metadata" DRAFT_INPUTS="$REDGUM_DIR/downloads"
export WORK="$REDGUM_DIR/migration" OUT="$REDGUM_DIR/native"
export RECIPES="$WORK/recipes"
test -f "$OLD" && test -f "$DRAFT" || exit 1
mkdir -p "$RECIPES"
PYTHONPATH=tools/conversion python3 - <<'PY'
import json, os, shutil
from pathlib import Path
from inputs import Inputs, shard
from planner import DRAFT, Planner

inputs = Inputs(Path(os.environ["REDGUM_DIR"]).resolve())
plan = Planner(Path("build/conversion").resolve(), inputs)
plan.prepare()
recipes = Path(os.environ["RECIPES"])
for name, rows in [("sources", plan.rows), ("dspark", plan.draft)]:
    with (recipes / (name + ".jsonl")).open("w") as stream:
        for row in rows.values():
            print(json.dumps(row), file=stream)
shutil.copyfile(inputs.meta / "engram.safetensors", recipes / "engram.safetensors")
for number in DRAFT:
    inputs.materialize(shard(number))
PY
```

Run the following checks from the repository root with the complete RAD
still in place. The final command prints a storage estimate.

```bash
set -euo pipefail
T=tools/conversion
mkdir -p "$WORK/cache" "$WORK/verified" "$OUT"
export OMP_NUM_THREADS=12 OMP_WAIT_POLICY=PASSIVE
g++ -O3 -std=c++20 -fopenmp -fPIC -shared "$T/engram_codec.cpp" -o "$WORK/codec.so"
python3 "$T/recover.py" "$HEADERS" "$WORK/cache"
python3 "$T/reassemble.py" "$HEADERS" "$OLD" "$WORK/cache" "$WORK/codec.so" \
    "$WORK/verified" --sensor "$SENSOR"
python3 "$T/audit.py" "$HEADERS" "$WORK/cache" "$WORK/verified" "$OLD" \
    "$RECIPES" "$DRAFT" "$DRAFT_INPUTS" --sensor "$SENSOR"
python3 "$T/dense.py" "$HEADERS" "$WORK/cache" "$WORK/verified" "$OUT/dense.rgd"
plan_native() {
    python3 "$T/migrate.py" "$HEADERS" "$1" "$WORK/cache" "$WORK/codec.so" \
        "$WORK/verified" "$OUT" --sensor "$SENSOR" "${@:2}"
}
plan_native "$OLD"
```

The default migration command only estimates storage and checks inputs. To
retain the entire source when space permits, use `plan_native "$OLD" --write`.
This requires room for the new core and table in addition to the source.

### Space-constrained conversion

**This path irreversibly removes data from the original file.** Stop all
readers and disable any automatic relaunch before renaming the checkpoint.
Use only on a filesystem with 4 KiB blocks and hole punching. Make sure the
source can be obtained again. The original becomes unsuitable for inference
as soon as the first extent is released.

```bash
retired="$OLD.retiring"
test ! -e "$retired"
mv -T -- "$OLD" "$retired"
sync -f "$(dirname "$retired")"
plan_native "$retired" --consume-retired
```

Each Engram chunk contains up to 122,880 rows. The writer syncs a chunk,
reads it back, unpacks values and scales and checks their hash against the
record from source reconstruction. It commits that digest to SQLite before
releasing the corresponding BF16 pages. Expert chunks each contain four
experts. The writer checks their bytes directly and only releases original
expert extents as needed for space. A second sensor check runs between
chunks. At 71 °C the writer waits for the drive to reach 64 °C or below.

If interrupted, rerun only the same `plan_native "$retired" --consume-retired`
command with the same files and journal. Preserve the partial outputs, inode
identities, reconstruction records and downloaded ranges. The writer checks
completed chunks on restart. The finished directory includes `native.json`,
`dense.hashes.json` and the three model files. Keep the verification records
with the model. The worker opens the two sidecars beside `core.rgm`.

```bash
python3 "$T/check_native.py" "$OUT" --verified "$WORK/verified" --sensor "$SENSOR"
```

The [standalone checker](../tools/conversion/check_native.py) streams the
files and verifies their indices, retained tensors, all experts, dense
matrices, Engram codes, scales and page padding. For trusted provenance,
preserve separate copies of the verified manifests.

## Running the native model

Build the worker and Python environment using the [installation
instructions](../README.md). Use the same pinned tokenizer, DSpark file
and optional [vision encoder](vision.md). Set `OUT` and `DRAFT` as above.
The launcher recognises the native header and selects the
[native profile](../profiles/native-r9700.sh) with 2,384 hot slots.
The original main RAD retains the [v0.1 profile](../profiles/dual-r9700.sh)
and 2,464 slots. Set the model explicitly when using `core.rgm`.

```bash
export REDGUM_MODEL="$OUT/core.rgm"
export REDGUM_DRAFT="$DRAFT"
export REDGUM_TOKENIZER=/path/to/tokenizer-directory
export REDGUM_VISION=/path/to/vision.safetensors
scripts/serve.sh check
scripts/serve.sh worker
```

Omit the vision variable for a text-only installation. The launch check
opens both sidecar headers, the main index and the draft. Use the separate
streaming checker for full integrity verification. Wait for `HTTP ready`,
then use `scripts/serve.sh adapter` from a second shell with the same
tokenizer and Python environment. This build still handles one generation
at a time. Only one model worker can fit on the reference machine.

## Separating precision changes from performance tuning

We first loaded the original dense sidecar while retaining the BF16 Engram
plane. This isolates the precision change from the new SSD layout. Fitting
the bigger weights required reducing GPU expert slots to 2,320. One mixed
pass reached 56.35 tokens/s using 15.06 logical cores on average. The five
code and tool prompts averaged 1,260.52 and 1,322.34 tokens/s respectively.
The process read 5.07 GiB from storage during prompt testing and 12.40 GiB
during the mixed test. Two fixed and two varied chat sequences gave median
first responses of 186.65 ms for starts and 212.24 ms for follow-ups.

All six short quality checks, 17 vision workflows and client checks passed.
In the additional [coding checks](../tests/native_quality.py), three of five
passed. The model found the requested identifier in the complete source file,
located an off-by-one error and supplied the expected patch. It gave the
right number with unwanted explanation in one test and miscalculated a
negative-step Python slice in another. The timed 9,024-token code fixture
omits the line defining the answer, so only the full-file fixture is scored
for retrieval.

### GPU storage and arithmetic

The BF16 head occupies about 631 MiB per card. We can keep every bit of
each value while moving fewer bytes. The [head encoder](../src/bf16_head.hpp)
stores the sign and all seven fraction bits together, then uses four bits
for the exponent or an escape. Escapes select the original BF16 value from
a small per-row array. If a row exceeds capacity the entire rank uses raw
BF16. Every compressed rank must pass a complete round trip before upload.
Set `DS_RAW_HEAD=1` to force raw BF16.

Across the two GPUs, 2,714,880 FP32 vocabulary scores at widths one through
six matched the uncompressed calculation bit for bit. At three positions
the head kernel took 807 and 810 µs, down from 1,061 and 1,060 µs. The
saving applies to the head alone. Each card also freed about 154 MiB.

The draft's original BF16 expansions of MXFP8 matrices can be represented
exactly in GPU memory by choosing a valid shared exponent per 32 by 32 tile.
[Mode 5](../src/spark_pack.hpp) refuses any coefficient requiring rounding.
Markov matrices stay in BF16. This saves another 320 MiB per rank. All
1,324,032 test outputs matched mode 1 across both cards, including the
wrapped 128-position ring. Repeated kernel tests can be cache sensitive.
End-to-end comparisons must include the target verification work.

```bash
make build/bin/native_dense build/bin/native_head build/bin/native_draft
for rank in 0 1; do
    ROCR_VISIBLE_DEVICES=$rank build/bin/native_dense
    ROCR_VISIBLE_DEVICES=$rank build/bin/native_head "$OUT/dense.rgd" "$rank"
    ROCR_VISIBLE_DEVICES=$rank build/bin/native_draft "$DRAFT" "$rank"
done
```

### Verifier and prefill microbenchmarks

On gfx1201 the fused input and shared gate kernels combine two jobs. One
set of waves calculates residual stream mixing, while another consumes
MXFP8 projections. The two paths share a register budget. Reading the
link coefficient before widening its input, reducing link loop unrolling
from 16 to 8 and giving adjacent blocks contiguous projection rows all
helped. The first integration missed the load ordering change, and the
small benchmark caught the lost speedup before the full run.

The following are sums of the median kernel times in microseconds for
one layer's attention input and shared gate. Each comparison used rotating
buffers, 15 shuffled passes, identical data and exact output comparisons.

| Rank | Positions | Initial MXFP8 | Revised MXFP8 |
|---|---:|---:|---:|
| 0 | 2 | 76.3 | 49.7 |
| 0 | 3 | 72.1 | 52.4 |
| 0 | 4 | 69.5 | 54.9 |
| 1 | 2 | 72.0 | 45.0 |
| 1 | 3 | 68.5 | 48.2 |
| 1 | 4 | 66.3 | 50.1 |

In prefill, eligible batches of 2,048 or more positions now write the
expanded BF16 values directly into the 16 by 16 layout consumed by the
WMMA instructions. This avoids an intermediate write and read. Adding
the isolated median times for preparing the ten projection matrices per
layer gave 715 to 338 µs on rank 0 and 688 to 324 µs on rank 1. This
excludes matrix multiplication, attention, routing and expert execution.
The numerical test compares both packing paths at 2,049 positions with the
input at the start of the scratch arena, including a partial last tile.

## First complete native run

This local test used 2,384 GPU expert slots, 28 configured CPU workers,
DSpark projection mode 5, the reversible BF16 head, vision and 262,144
positions. A private test worker allowed changes to scheduling between
requests. The first pass used the control scheduling settings. Both API
listeners were restricted to loopback.

| Metric | First native pass | Target |
|---|---:|---:|
| Mixed decode, 12,957 timed tokens | 60.024 tokens/s | ≥60 |
| Code prompt, five runs | 1,269.37 tokens/s | ≥1,250 |
| Tool prompt, five runs | 1,339.88 tokens/s | ≥1,300 |
| Median warm chat start, 20 requests | 183.87 ms | ≤200 |
| Median warm follow-up, 24 requests | 208.13 ms | ≤250 |
| Median resume, four requests | 203.89 ms | Measure |
| Mixed suite CPU use | 15.46 logical cores | ≤16 |

The first code request after startup ran at 940.56 tokens/s. Fixed and
varied new chats had medians of 144.55 and 221.66 ms, respectively. The
combined p95 for starts was 363.84 ms. This first pass barely clears the
decode threshold. A single observation cannot establish repeatability.

All 35 answers, token counts and stop reasons matched the earlier
original-dense run that used the BF16 table. The six short quality checks
passed again. Changing from v0.1 dense weights to original weights changed
33 of the 35 outputs, with identical lengths and stop reasons. Textual
agreement with the lower-precision control is not a quality metric.

The worker read 5.28 GiB physically during prompt testing and 12.38 GiB in
the mixed suite. The corresponding first control passes read 5.76 and
12.62 GiB. The reduction in random reads was much smaller than the storage
saving. Both layouts can require a full page for a single missing row, and
the OS may retain different pages between runs. The SSD peaked at 65.85 °C.
Minimum reported available host memory was 14.83 GiB, with 558 and 768 MiB
of free VRAM on the two cards. The service used no swap.

## CPU scheduling and repeat runs

The scheduling screen used eight shortened requests from the mixed suite.
Each trial generated 1,944 timed tokens. This smaller test spends much
more of its wall time decoding than the full mixed benchmark. Its CPU
figures apply to these eight requests only.

The original waits averaged 56.39 to 56.67 tokens/s on 19.88 to 19.95
logical cores. Skipping advance wakeups entirely saved some CPU time but
fell to 55.76 tokens/s. Changing the pair weights, expert placement
threshold, draft length price or coordinator sleep showed no consistent
gain. All 16 trials produced the same answers as their initial control.

The selected profile delays the first CPU wakeup in a split verification
until the local attention output is available. It reduces idle polling
from 256 iterations to 32 and limits advance polling to 2,048 iterations.
Short cached prompts retain their own worker team. This setting measured
56.54 and 56.49 tokens/s on 19.78 and 19.76 logical cores. The effect was
small. A full mixed pass with these settings measured 60.27 tokens/s on
15.35 cores with all 35 answers unchanged.

## Native precision benchmarks

We measured v0.2.0 on 20 December 2026.

We rebuilt the worker without the private parameter controls and restarted
it on both R9700s. The public source profile selects 2,384 hot GPU slots
and 12,976 experts in CPU memory. Vision, 256K context, prefix caching and
DSpark were active. The following two passes ran on the same worker.

| Metric | Pass 1 | Pass 2 | Pooled | Fresh v0.1 control |
|---|---:|---:|---:|---:|
| Mixed decode, tokens/s | 60.25 | 60.35 | 60.30 | 59.27 |
| Uncached code prompt, tokens/s | 1,271.91 | 1,268.68 | 1,270.30 | 1,257.86 |
| Uncached tool prompt, tokens/s | 1,308.38 | 1,328.76 | 1,318.49 | 1,316.90 |
| Average logical cores in mixed suite | 15.31 | 15.34 | 15.33 | 15.27 |
| Worker reads during mixed suite, GiB | 11.52 | 8.36 | 19.88 total | 21.26 total |
| Worker reads during prompt tests, GiB | 4.07 | <0.01 | 4.07 total | 5.97 total |

Peak service memory during the mixed runs was 233.43 GiB.
The two passes timed 25,914 output tokens in total. Throughput divides
their count by summed generation time. Each prompt column pools five runs
per pass with no prefix reuse. The first request after loading reached
1,018.58 tokens/s. All 35 outputs in each pass matched the original-dense
test with BF16 Engram, including lengths and stop reasons. The six short
quality tests passed. The extended coding results were unchanged, including
the two failures described above.

The mixed workload read 6.46% fewer physical bytes across the two passes
than the fresh control. We used the worker's Linux read accounting and
allowed the page cache to warm. Prompt contents, concurrent reads and
prior cache state matter. The benchmark observed up to 67.85 °C at the
model SSD, a minimum 15.74 GiB of available RAM, 557 and 768 MiB of free
VRAM and zero service swap. The CPU figure is a wall-time average across
the whole mixed suite. It does not impose a hard CPU limit.

| Warm requests | Count | Fixed median ms | Varied median ms | Overall median ms | Overall p95 ms |
|---|---:|---:|---:|---:|---:|
| New chat | 40 | 148.49 | 215.30 | 179.57 | 294.78 |
| Follow-up | 48 | 190.20 | 250.25 | 207.16 | 272.73 |
| Resume | 8 | 171.96 | 212.62 | 195.81 | 225.24 |

The overall medians met the 200 and 250 ms targets. The varied subset
alone exceeded both. Requests went through the local client adapter.
These times exclude home network delay.

### Context and client validation

With 262,136 input tokens and room for eight more, the text retrieval
fixture returned the expected word after 235.67 seconds. Repeating it
reused all 262,136 input positions and returned the first answer text
in 215 ms. Branching from the last 120 positions and switching away and
back both preserved 262,016 positions. An extra output token correctly
triggered a context error. This long sequence of tests read 2.77 GiB
from the SSD with the existing page cache.

All 17 synthetic screenshot and coding workflows passed. The OpenAI and
Anthropic SDK checks covered streaming, tool calls, structured input
and image handling. The image-plus-text retrieval test recovered both
values at 32,760 positions.
When extended to 262,136 positions it reused 32,640 cached positions,
produced the same two correct values and took 216.13 seconds to first
text. An exact repeat reused the full prefix and took 231 ms. The
over-limit image request was rejected. The image-context sequence read
4.11 GiB physically. The lowest available memory during the quality,
cache and image checks was 15.29 GiB of system RAM and 553 and 768 MiB
of VRAM. These figures apply to this single active request configuration.

## Comparison after storage migration

A host-only compatibility worker loaded the saved v0.1 dense planes and
used the verified native files for MXFP4 experts and Engram. It used
2,464 GPU slots and the v0.1 scheduling profile. This is a separate
comparison from the fresh control using the untouched v0.1 checkpoint.

In one pass it produced exactly the same 35 answers, token counts and
stop reasons as the original v0.1 control. It ran at 60.63 mixed tokens/s,
1,257.90 code prompt tokens/s and 1,312.92 tool prompt tokens/s with
15.32 logical cores on average. The six short quality checks passed. The
additional coding checks scored three out of five on both weight sets.
Both gave 12 for the slice whose correct sum is 9. Both calculated 482
but ignored the digits-only instruction. The compatibility worker finished
its explanation and the native response reached the 256-token cap.

The native profile met the throughput targets while restoring original
precision. The small difference between 60.30 on two native passes and
60.63 on one compatibility pass does not establish a speed advantage for
either. These few coding examples also cannot establish a general quality
improvement.
