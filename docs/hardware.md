# Will Redgum run on my machine?

We tested Redgum v0.5.0 on a single Linux workstation. The most important checks are **CPU numbering, available memory and which SSD holds the model**. Two cards with enough combined VRAM are only part of the requirement.

| Component | What we tested | What to check on another machine |
|---|---|---|
| GPUs | Two 32 GiB AMD Radeon AI PRO R9700s | Both must be visible to HIP as `gfx1201`. The build targets that architecture. Leave both cards idle. |
| CPU | One AMD EPYC 7642, 48 cores, SMT on, 96 logical CPUs | The worker targets Zen 2 and pins work to specific CPU IDs. Check the layout below. |
| Host memory | 256 GB installed | The highest sampled worker service memory was 235.64 GiB in the [v0.5.0 tests](benchmarks-v0.5.0.md). The worker checks memory and swap growth while loading. |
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

The [worker frontend](../server/serve.py) defaults to serial generation. To enable concurrent generation, use the same native model and tokenizer environment as the README and start the worker with

```sh
REDGUM_CONCURRENT=1 scripts/serve.sh worker
```

The [v0.5.0 concurrency benchmarks](concurrency.md#v050-results) also set `REDGUM_ADAPTIVE=1`. This lets the scheduler adjust the time it spends generating replies between chunks of a large incoming prompt. For normal use, leave `REDGUM_PROFILE_TIME` unset.

The scheduler admits up to four clients, each with its own token history, attention state and generator. A single request can use 262,144 positions. Prompt and maximum output count towards the reservation. The default pool can hold four reservations of 65,536 positions, two of 131,072 or a mixture that fits. Set realistic output limits. Large limits can cause another request to wait even if the output turns out to be short. Allocations are contiguous with 128-position alignment, so fragmentation can also cause a wait.

To test a larger aggregate pool on the native profile, set both `REDGUM_CONCURRENT=1` and `REDGUM_DOUBLE_HISTORY=1` when starting the worker. This adds 800 MiB per GPU and moves 64 experts into host RAM, about 1.09 GiB across both ranks. It retains the same maximum per request. Check host and device memory before trying it. The default pool leaves more headroom.

See [concurrent benchmarks and limitations](concurrency.md), [the original admission checks](../tests/test_concurrency.py) and [scheduler tests](../tests/test_streams.py). The README reports single and concurrent results separately.

## Upgrading the native profile

The native checkpoint format and model ID are unchanged from v0.2.0 through v0.5.0. Rebuild from the new source and restart both the worker and adapter. Keep the existing `REDGUM_DIR`, `REDGUM_MODEL`, tokenizer, draft and optional vision settings. See the upgrade steps for [v0.4.0](../README.md#upgrading-from-v040) or [v0.2.0 and v0.3.0](../README.md#upgrading-from-v020-or-v030). You can override the [generation controls](clients.md#generation-controls) per request.

## Further checks

[Build verification](reproducible-build.md) describes clean rebuilds and an explicit GPU numerical test. The [vision guide](vision.md) covers optional weight extraction and manual launch commands. Keep both local services private. They assume trusted clients and have no built-in authentication.
