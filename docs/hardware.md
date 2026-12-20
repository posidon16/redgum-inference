# Will Redgum run on my machine?

Redgum v0.2.0 targets one Linux workstation. The most important checks are **CPU numbering, available memory and which SSD holds the model**. Two cards with enough combined VRAM are only part of the requirement.

| Component | What we tested | What to check on another machine |
|---|---|---|
| GPUs | Two 32 GiB AMD Radeon AI PRO R9700s | Both must be visible to HIP as `gfx1201`. The build targets that architecture. Leave both cards idle. |
| CPU | One AMD EPYC 7642, 48 cores, SMT on, 96 logical CPUs | The worker targets Zen 2 and pins work to specific CPU IDs. Check the layout below. |
| Host memory | 256 GB installed | The service peaked at 233.43 GiB during the mixed runs. The worker checks memory and swap growth while loading. |
| Storage | 1 TB NVMe with a readable temperature sensor | Use a local filesystem with sparse files, memory mapping, hard links and direct I/O. Keep the repository and model there. |
| OS | Ubuntu 24.04.5 LTS, x86-64 | The worker uses Linux affinity, memory policy, direct I/O and AMD device interfaces. |

We have no verified profile for a single GPU, NVIDIA cards, a different AMD architecture, CPU-only inference or a different CPU topology. A different machine may need source changes. In particular, lowering the context setting alone won't free enough memory to drop a GPU.

## Software

We used Python 3.12.3, GNU Make, host Clang 18.1.3, a ROCm SDK with AMD Clang 24.0.0git, and a working AMD kernel driver. The host compiler and ROCm compiler are separate. Inspect your setup with

```bash
export SDK=/opt/rocm
clang++ --version
"$SDK/lib/llvm/bin/clang++" --version
rocminfo | grep gfx1201
numactl --hardware
lsblk -o NAME,SIZE,MODEL,MOUNTPOINTS
```

On Ubuntu 24.04, common build dependencies are available with

```bash
sudo apt install build-essential clang-18 libomp-18-dev cmake ninja-build git tar \
    python3-venv python3-pip numactl
export PATH="/usr/lib/llvm-18/bin:$PATH"
```

Install the AMD driver and ROCm SDK separately. The Makefile expects `$SDK/include`, `$SDK/lib/libamdhip64.so` and `$SDK/lib/llvm/bin/clang++`. The serving user needs access to `/dev/kfd` and the GPUs' render devices. Use an ordinary user for the build and server.

The [installer](../scripts/install.sh) builds one worker compilation unit at a time, creates `build/venv` and installs Python dependencies there. The converter uses CMake 3.21 or newer, Ninja, OpenMP and Git. We tested CMake 3.31.6 and Ninja 1.11.1. Run the following from the repository root on the model drive.

```bash
scripts/install.sh --vision --converter
scripts/serve.sh hardware
```

The hardware check reads Linux device information without allocating GPU memory. It reports free memory even if another service is using the cards. After [model preparation](../README.md#prepare-the-model), `scripts/serve.sh check` also checks the model disk, tokenizer, template, optional vision digest and the main checkpoint and DSpark draft with [the worker's metadata reader](../src/model.hpp). The separate `worker` command checks for at least 240 GiB available host memory and 31 GiB free per card before starting. These are launch checks for the reference profile. Allocation can still fail, especially under a cgroup limit.

## CPU and SSD placement

The [native profile](../profiles/native-r9700.sh) runs 28 CPU workers. It interleaves memory across NUMA nodes 0 through 3 and uses more specific policies for the expert pools. On our machine the node CPU lists are

| Node | First hardware threads | SMT siblings |
|---|---|---|
| 0 | 0–11 | 48–59 |
| 1 | 12–23 | 60–71 |
| 2 | 24–35 | 72–83 |
| 3 | 36–47 | 84–95 |

If your numbering differs, review [thread placement](../src/team.hpp), [producer affinity](../src/worker.cpp) and [memory allocation](../src/resident.hpp) together. Matching the processor name alone doesn't guarantee the same layout.

The worker reads the temperature of `/sys/class/nvme/nvme0`. The launcher checks that the main model lives on that controller. A different drive, RAID or an indirect device mapping needs a review of the temperature guard and launcher. Confirm the physical drive before changing either. The worker can pause heavy reads when that sensor reaches 73 °C.

The model and draft cache use `O_DIRECT`. Reserve at least 7 GiB for the cache under `build/cache`. A first start can take several minutes. Wait for `HTTP ready` before launching the adapter. For the commands, see [Start the server](../README.md#start-the-server).

## Concurrency

Multiple editors can submit work to the same adapter. [The adapter](../server/adapter.py) admits four simultaneous POSTs across the supported APIs, including token counting. Additional requests get HTTP 429. Clients should back off and retry. There is no guarantee of first-in, first-out scheduling.

[The frontend](../server/serve.py) holds a lock from the start of each generation through its final timing record. One stream can therefore keep three other requests waiting. The 256K limit applies to a single request's combined input and output. A conversation switch may replace the current [attention history](../src/prefix_cache.hpp).

True simultaneous generation is possible in principle. A second worker would duplicate allocations where we measured just 329 MiB and 499 MiB of free VRAM. A better experiment would share weights, give each active conversation its own attention and draft state, and schedule small chunks of prompt processing between generation steps. Start with two 32K contexts and compare per-user latency, total throughput, cache isolation and memory use against two sequential requests. Redgum has no switch for this today.

[Concurrency tests](../tests/test_concurrency.py) exercise the admission limit and worker lock with a simulated pipe. The published performance numbers all use one active generation.

## Further checks

[Build verification](reproducible-build.md) describes clean rebuilds and an explicit GPU numerical test. The [vision guide](vision.md) covers optional weight extraction and manual launch commands. Keep both local services private. They assume trusted clients and have no built-in authentication.
