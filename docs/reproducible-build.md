# Six-token Q5 verification kernel

19 December 2026 · Linux x86-64 · gfx1201

## What varied

Six separate builds of the original GPU translation unit, using the same flags, produced four distinct objects. Only the six-token, five-bit instantiation of `verify::reused` had different instructions among the 399 functions checked in that device image. Disassembly showed different ordering of loads, wait instructions and arithmetic scheduling. The exact compiler pass responsible remains unidentified.

One control build reproduced the deployed early176a worker byte for byte. Changing the order of compiler options also changed HIP compilation unit identifiers. Redgum uses the original flag order and maintains separate multiply and add operations with `-ffp-contract=off`.

## Why the index change works

The [dense projection](../src/verify_dense.inc) uses Q5 weight codes and 6-bit scale and minimum fields. Each block has eight fields per plane. Four consecutive fields fit in three bytes. For group g from 0 through 3, the lane's coordinate is

```text
k = 32 * (lane & 4) + 32 * g + 8 * (lane & 3)
k / 32 = (lane & 4) + g         (integer division)
```

The last term contributes at most 24, so it never advances the field number. Each lane reads fields 0–3 or 4–7 of its block. Select the three-byte pack at byte offset `6 * block + 3 * ((lane & 4) / 4)` and decode field g within it. This removes the repeated calculation of the pack address for the six-token Q5 case. The weight values, accumulation order in the source, precision and routing are unchanged.

## Reproduce the checks

Set `SDK` in the environment to the absolute path of the ROCm SDK. The rebuild check compiles in fresh scratch directories under `build/` and compares all four HIP objects, including vision, and the final worker. It does not load the model or use a GPU. Keep the SDK location fixed because the runtime library path is embedded in the executable.

```sh
export SDK=/opt/rocm
python3 tests/check_rebuild.py --runs 3
```

The [numerical test](../tests/q5_six.cpp) uses the built worker objects, one GPU at a time and synthetic inputs. It requires no model files. Select the appropriate ROCm device indices for the host.

```sh
ROCR_VISIBLE_DEVICES=0 make check-q5
ROCR_VISIBLE_DEVICES=1 make check-q5
```

Eight isolated candidate builds produced identical workers with host Clang 18.1.3 and AMD Clang 24.0.0git (d6f6cb691863e9258034ab48c1dfce21689d5606). Only the intended function changed among the 399 compared. All four original variants and the candidate matched the scalar CPU decoder on both R9700s. Each test compared 13,698 outputs across widths 256, 1024, 1280, 4096 and 5120, including single and grouped BF16 projections, FP32 logits, partial row groups and surrounding state. A one-off negative control that swapped neighboring scale indices in the CPU reference failed immediately.

These results cover the tested toolchain and synthetic cases. They do not establish identical builds across compiler versions or prove full-model performance and quality. The [standalone inference results](end-to-end.md) cover a separate full-model run with this change on both R9700s.
