# Redgum

Hybrid CPU and GPU inference for **DeepSeek V4.1 Flash 1214** on AMD Radeon hardware.

Redgum is an independent C++20 and HIP inference engine with optional native image input. It keeps all six routed experts and the shared expert active for each token at each layer. It stores routed weights in native MXFP4, uses BF16 activations and Engram rows, and reads the dense projections in their converted Q5/Q6/Q8 formats.

[Native vision setup](docs/vision.md) covers the optional 926 MiB vision weights, screenshots, function tools and the local Chat Completions, Responses and Messages interfaces. Text-only deployments can keep using their existing checkpoints. See [coding assistant configurations](docs/clients.md) for tested clients and [vision results](docs/vision-results.md) for measured performance and limits.

**Status — local development preview.** This tree starts from the early176a worker snapshot. The original standalone text build passed [end-to-end inference checks](docs/end-to-end.md) on the reference system with prepared weights. Model conversion, public benchmarks and a licensing and attribution review are still pending. No weights are included.

## Reference system

The original deployment used Linux, two Radeon AI PRO R9700 cards (gfx1201, 32 GiB each), an EPYC 7642, 256 GB of host RAM across four NUMA nodes, and a 1 TB NVMe model drive. The worker places 2,464 expert slots across the two cards, keeps the rest in RAM and reads Engram rows from SSD. DSpark drafts candidate tokens for greedy generation.

The worker assumes a particular CPU topology and monitors the device at `/sys/class/nvme/nvme0`. Check that this is the model drive before testing. Other CPU layouts, GPU models and drive mappings are unverified.

## Build the worker

Use GNU Make, a C++20 host Clang compiler and a ROCm SDK containing `lib/llvm/bin/clang++` with gfx1201 support. The default SDK prefix is `/opt/rocm`. Override it with the SDK root when necessary.

```sh
make -j1 SDK=/opt/rocm
python3 tests/check_package.py
```

The target is `build/bin/worker`. It expects a private pipe from the Python server. The build also stages the [expert placement order](profiles/expert-order.txt) in `build/fixtures/order`. The [test headers](tests/) are compile-time dependencies. Build output and runtime caches belong outside Git.

To compare clean builds, export the same SDK path and run `python3 tests/check_rebuild.py --runs 3`. On a gfx1201 GPU, `make check-q5` compares six-token Q5 projection results against a scalar reference without model weights. See [build reproducibility and GPU checks](docs/reproducible-build.md) for the change, test coverage and limitations.

## Server components

- [Worker frontend](server/serve.py) serves local completions with optional image spans and serializes requests on a single worker.
- [Coding assistant adapter](server/adapter.py) renders tool schemas, parses calls and streams results. It only binds to loopback. The client executes tools.
- [Reference profile](profiles/dual-r9700.sh) supplies tuning variables for the 28-worker, 2,464-slot configuration. Source it in a dedicated Bash subshell with `REDGUM_DRAFT` set to the absolute path of the DSpark RAD sidecar.
- [Python requirements](requirements.txt) cover the tokenizer and chat template. The reference profile also needs Linux numactl and a writable `build/cache` directory on the model SSD.

A prepared RAD1 v2 main checkpoint, its matching DSpark sidecar and the original 1214 tokenizer and chat template are required. To check rendering offline, set `REDGUM_TOKENIZER` to the directory containing `tokenizer.json` and `chat_template.jinja`, install the Python requirements, then run `python3 tests/check_package.py --formatter`. Neither check starts inference.

## Text baseline results

The standalone worker matched all 70 responses from two runs of the reference suite. The first 9,024-token prompt after loading took 13.38 seconds to show text, compared with 9.82 seconds in the saved deployment. Each build had one observed startup. See [end-to-end validation](docs/end-to-end.md) for the methods, results and limitations.

| Workload | Standalone Redgum |
|---|---:|
| Two 35-request mixed suites, greedy, zero prompt reuse | 60.30 generated tokens/s pooled |
| Average logical CPU cores over the suites | 15.19 |
| Code and tool inputs, 9,024 and 8,229 tokens, zero reuse after startup | 1,259 and 1,316 prompt tokens/s |
| Median first visible output, warmed new chat and primary follow-up | 182 ms and 207 ms |
| Extended varied follow-up median | 234 ms |
| Retrieval at 262,136 input tokens with eight output positions reserved | Passed |

The 256K retrieval check used a short answer. Sustained generation speed at a populated 256K context remains unmeasured.

## Before the first release

- Package a reproducible conversion process, launch checks and a public benchmark with redistributable inputs.
- Review the origin and licensing of source, templates, conversion patches and fixtures. Add the applicable license and notices.
- Document the supported hardware profile and make storage and CPU placement configurable.
