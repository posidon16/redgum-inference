# Redgum

Redgum is a local inference engine for [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). **Redgum v0.3.0 serves up to four independent conversations from one copy of the model at its original weight precision.** On two AMD Radeon AI PRO R9700s and an EPYC 7642, we measured about **60 tokens/s** for one user and **17 tokens/s each** for four simultaneous replies. The default **256K context** is shared across active requests.

All 15,360 routed experts keep their **MXFP4** weights and scales. The dense projections, shared experts and Engram lookup table keep their **MXFP8** values and scales. The token embeddings and output head stay in **BF16**. Redgum [checks the weights against the original files](docs/native-precision.md#source-recovery-and-verification) and applies no additional weight quantisation.

The main checkpoint takes **473.63 GiB** on disk, down from 641.87 GiB in v0.1.0. The two GPUs share the work with the CPU. Redgum keeps frequently used experts in the GPUs’ **64 GiB of combined VRAM**, holds the remaining experts in system RAM and reads rows from the **195.32 GiB** Engram table on NVMe as needed.

**v0.4.0 development branch** · Chat now defaults to temperature 1.0, top_p 1.0 and medium thinking. At these settings, [sampled decoding](docs/sampled-reasoning.md) rose from 32.54 to 50.55 tokens/s on three matched prompts. See [generation controls](docs/clients.md#generation-controls-in-v040) for per-request overrides. The benchmark tables below describe v0.3.0.

### Reference system

| Component | Hardware we used |
|---|---|
| GPUs | 2 × AMD Radeon AI PRO R9700, 32 GiB each (`gfx1201`) |
| CPU | AMD EPYC 7642, 48 cores, 96 threads, four NUMA nodes |
| Memory | 256 GB RAM DDR4 2400 ECC |
| Storage | 1 TB NVMe SSD for the model, draft and runtime cache |

We tested v0.3.0 on this system. CPU placement and SSD temperature monitoring depend on the machine's layout. Check the [hardware guide](docs/hardware.md) before downloading the model.

## Benchmarks

### Concurrent generation in v0.3.0

| Active clients | Tokens/s per client | Combined tokens/s |
|---|---:|---:|
| 1 | 60.64 | 60.64 |
| 2 | 27.35 | 54.69 |
| 3 | 20.31–20.35 | 61.01 |
| 4 | 17.02–17.05 | 68.10 |

The single-user result covers 35 mixed prompts. With two to four clients, each requested a different 512-token greedy reply. We measured the interval when all clients were generating together. These runs used the optional adaptive scheduler. Four clients each filling a 64K context sustained about **16 tokens/s each**. Long prompts can pause other streams, and a queue with many large prompts can take longer overall than serial execution.

See the [concurrency benchmarks](docs/concurrency.md) for scheduling options, sampled generation, time to first token and hardware limits.

### Single-user comparison

We ran the same greedy prompts with image support enabled and prompt reuse disabled. The v0.2.0 reference pools two passes. The v0.3.0 run used one pass with the concurrent scheduler enabled and one client. All 35 replies matched the reference exactly.

| Workload | v0.2.0 | v0.3.0 |
|---|---:|---:|
| Mixed generation | 60.30 tokens/s | 60.64 tokens/s |
| Processing 9,024 tokens of code, uncached | 1,270 tokens/s | 1,269 tokens/s |
| Processing an 8,229-token tool prompt, uncached | 1,318 tokens/s | 1,318 tokens/s |
| New chat with the system prompt and tools already cached | 180 ms | 177 ms |
| Follow-up in the active chat | 207 ms | 214 ms |
| Average CPU use during the mixed workload | 15.33 logical cores | 15.34 logical cores |

Prompt rates measure how quickly the worker reads input. Generation speed excludes the first token of each reply. Chat times are medians from the local HTTP request to the first visible text or complete tool call. Some long prompts and warm follow-ups were slightly slower. The [release comparison](docs/concurrency.md#what-the-release-check-found) includes a fresh v0.2.0 run and individual timings.

**At 256K context**, v0.3.0 processed 261,888 input tokens and generated 256 more. Code ran at 1,034 prompt tokens/s and 57.05 generated tokens/s. Prose ran at 1,033 and 42.39 respectively. Both answers matched v0.2.0 byte for byte.

[Benchmark results and methodology](docs/native-precision.md#native-precision-benchmarks) · [Long context, image input and client tests](docs/native-precision.md#context-and-client-validation)

## How it works

A Python server handles the client APIs. A C++20 worker runs the model using CPU threads and HIP kernels on both GPUs. The worker stays loaded between requests.

[![Redgum architecture showing the API server, inference worker, prefix cache, DeepSeek, DSpark and how the GPUs, CPU and SSD share the work](docs/architecture.svg)](docs/architecture.svg)

1. **Find what changed.** The [API adapter](server/adapter.py) formats the conversation and tools, then sends token IDs to the worker. The [prefix cache](src/prefix_cache.hpp) restores attention state for the matching part of the conversation. This is why a follow-up can start quickly even in a long chat.
2. **Read the prompt.** The [prompt processor](src/prompt.hpp) handles new input in chunks of up to 16,384 tokens. Recent token sequences determine which rows of DeepSeek's Engram table are needed. [Background readers](src/engram_reads.hpp) fetch those rows from the SSD while other computation continues.
3. **Split the work.** In each of the 40 layers, the model picks six of 384 experts for the current token. Redgum runs all six plus a shared expert. Initially, 2,384 routed experts live on the GPUs and 12,976 in host RAM. [Placement](src/chat_placement.hpp) adapts to the experts used by the conversation. The GPUs handle attention and dense projections while the CPU and GPUs share expert computation.
4. **Generate the reply.** During greedy decoding, [DSpark](src/draft_policy.hpp) can propose up to five tokens ahead. The [main model](src/block_trial.hpp) checks them together and keeps the matching sequence. For sampled replies, the worker draws from the main model at each verified position and keeps the matching draft prefix. Simultaneous sampled clients share a target batch. The server streams text and tool calls back to the client.

By default the worker generates one reply at a time. Enable [concurrent inference](docs/hardware.md#concurrency) to let the [scheduler](server/scheduler.py) group work from up to four clients. Each conversation keeps its own attention history, prefix cache and sampling state. The adapter accepts four simultaneous POST requests and returns HTTP 429 when all four are busy.

## How to build it

### Build the worker

Install the [system dependencies](docs/hardware.md#software) and run these commands from the repository root on the model SSD. Set `SDK` to your ROCm installation.

```bash
export SDK=/opt/rocm
scripts/install.sh --converter
scripts/serve.sh hardware
```

The installer builds the worker and CPU converter and creates a Python environment under `build/`. For [optional screenshot input](docs/vision.md), add `--vision` to the install command. If you already have the three native files, DSpark draft and tokenizer, omit `--converter` and skip to the server instructions.

### Prepare the model

The current build process starts from a [v0.1.0 RAD checkpoint](docs/conversion.md#what-you-get). If you already have one, go straight to the [native migration guide](docs/native-precision.md#reproducing-the-migration). Otherwise allow about **745 GiB free** for the first stage. Start with a small test that checks the model layout and converts two tensors.

```bash
source build/venv/bin/activate
export REDGUM_DIR="$PWD/build/model"
python tools/conversion/convert.py smoke --tools build/conversion --output "$REDGUM_DIR"
```

After the test passes, the following command downloads about **475 GiB** and builds the main checkpoint and DSpark draft in batches.

```bash
python -u tools/conversion/convert.py all --tools build/conversion --output "$REDGUM_DIR"
```

**To prepare the native checkpoint**, follow the [native migration guide](docs/native-precision.md#reproducing-the-migration) to create `core.rgm`, `dense.rgd` and `engram.rge` in `$REDGUM_DIR/native`. Keeping both checkpoints requires another 474 GiB plus working space. The single-drive option permanently consumes the original checkpoint. We verified migration from an existing RAD and the full draft conversion. A [fresh main RAD conversion](docs/conversion.md) still needs an end-to-end test.

### Start the server

With both GPUs idle, run the checks and start the worker in one terminal. The launcher detects the native profile from `core.rgm`. For a complete v0.1.0 checkpoint, leave `REDGUM_MODEL` unset to load `main.rad`.

```bash
export REDGUM_DIR="$PWD/build/model"
export REDGUM_MODEL="$REDGUM_DIR/native/core.rgm"
scripts/serve.sh check
scripts/serve.sh worker
```

For concurrent generation, replace the last command with `REDGUM_CONCURRENT=1 scripts/serve.sh worker`. The default pool fits one 256K, two 128K or four 64K requests, including the reserved output tokens. Existing v0.2.0 native weights work with v0.3.0.

Wait for `HTTP ready`, then start the adapter from the repository root in a second terminal.

```bash
REDGUM_DIR="$PWD/build/model" scripts/serve.sh adapter
```

Use **`http://127.0.0.1:18082/v1`** and model ID **`deepseek-v4.1-flash-1214`**. The [client guide](docs/clients.md) covers OpenCode, Aider, Codex CLI and Claude Code through OpenAI Chat Completions, OpenAI Responses and Anthropic Messages.

To test the server from a third terminal, send a short request.

```bash
curl -fsS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Reply with only OK"}],"temperature":0,"reasoning_effort":"none","max_tokens":8}'
```

Both services bind to loopback without authentication. Keep the worker's port 18081 private. For remote access, use a protected tunnel or authenticated gateway to the adapter.

## Licence and credits

Redgum is licensed under [MIT](LICENSE). See [NOTICE](NOTICE). Model weights are distributed separately. The model, tokenizer and third-party tools retain their own terms.

Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) for the model and reference implementation. Our checkpoint converter builds on [Radiance](https://codeberg.org/StillDeadcode/radiance) and [Hero422's MXFP4 work](https://codeberg.org/Hero422/radiance/commit/8e0524c107197997137c91d12e1d15d702a24749). [Saber Engine](https://github.com/GGZ14/saber-engine) informed our two-GPU experiments.
