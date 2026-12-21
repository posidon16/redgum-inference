# Redgum

Redgum is a local inference engine for [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). **Redgum v0.2.0 preserves the model’s original weight precision.** On two AMD Radeon AI PRO R9700s and an EPYC 7642, it generates **60 tokens/s**, reads code at **1,270 tokens/s** and supports a **256K context**.

All 15,360 routed experts keep their **MXFP4** weights and scales. The dense projections, shared experts and Engram lookup table keep their **MXFP8** values and scales. The token embeddings and output head stay in **BF16**. Redgum [checks the weights against the original files](docs/native-precision.md#source-recovery-and-verification) and applies no additional weight quantisation.

The main checkpoint takes **473.63 GiB** on disk, down from 641.87 GiB in v0.1.0. The two GPUs share the work with the CPU. Redgum keeps frequently used experts in the GPUs’ **64 GiB of combined VRAM**, holds the remaining experts in system RAM and reads rows from the **195.32 GiB** Engram table on NVMe as needed.

### Reference system

| Component | Hardware we used |
|---|---|
| GPUs | 2 × AMD Radeon AI PRO R9700, 32 GiB each (`gfx1201`) |
| CPU | AMD EPYC 7642, 48 cores, 96 threads, four NUMA nodes |
| Memory | 256 GB RAM DDR4 2400 ECC |
| Storage | 1 TB NVMe SSD for the model, draft and runtime cache |

This is the setup we tested for v0.2.0. CPU placement and SSD temperature monitoring depend on the machine's layout. Check the [hardware guide](docs/hardware.md) before downloading the model.

## Benchmarks

We ran v0.2.0 with image support enabled on the system above, one request at a time. The generation test used 35 different prompts twice, with greedy decoding and prompt reuse disabled.

| Workload | Result |
|---|---:|
| Generation across 70 replies, 25,914 timed tokens | **60.30 tokens/s** |
| Processing 9,024 tokens of code, uncached | **1,270 tokens/s** |
| Processing an 8,229-token tool prompt, uncached | **1,318 tokens/s** |
| New chat with the system prompt and tools already cached | **180 ms** to first output |
| Follow-up in the active chat | **207 ms** to first output |
| Average CPU use during the mixed workload | 15.33 logical cores |
| Peak service memory during the mixed workload | 233.43 GiB |

Prompt rates measure how quickly the worker reads input. Generation speed excludes the first token of each reply. Chat times are medians from the local HTTP request to the first visible text or complete tool call. When we varied the warm prompts, the medians were 215 ms for new chats and 250 ms for follow-ups.

**At 256K context**, Redgum correctly retrieved an answer from 262,136 input tokens with eight positions reserved for output. The first read took 235.67 seconds. Repeating the same request took 215 ms. We haven't measured sustained generation speed at that length.

[Benchmark results and methodology](docs/native-precision.md#native-precision-benchmarks) · [Long context, image input and client tests](docs/native-precision.md#context-and-client-validation)

## How it works

A Python server handles the client APIs. A C++20 worker runs the model using CPU threads and HIP kernels on both GPUs. The worker stays loaded between requests.

[![Redgum architecture showing the API server, inference worker, prefix cache, DeepSeek, DSpark and how the GPUs, CPU and SSD share the work](docs/architecture.svg)](docs/architecture.svg)

1. **Find what changed.** The [API adapter](server/adapter.py) formats the conversation and tools, then sends token IDs to the worker. The [prefix cache](src/prefix_cache.hpp) restores attention state for the matching part of the conversation. This is why a follow-up can start quickly even in a long chat.
2. **Read the prompt.** The [prompt processor](src/prompt.hpp) handles new input in chunks of up to 16,384 tokens. Recent token sequences determine which rows of DeepSeek's Engram table are needed. [Background readers](src/engram_reads.hpp) fetch those rows from the SSD while other computation continues.
3. **Split the work.** In each of the 40 layers, the model picks six of 384 experts for the current token. Redgum runs all six plus a shared expert. Initially, 2,384 routed experts live on the GPUs and 12,976 in host RAM. [Placement](src/chat_placement.hpp) adapts to the experts used by the conversation. The GPUs handle attention and dense projections while the CPU and GPUs share expert computation.
4. **Generate the reply.** During greedy decoding, [DSpark](src/draft_policy.hpp) can propose up to five tokens ahead. The [main model](src/block_trial.hpp) checks them together and keeps the matching sequence. With a nonzero temperature, the main model samples directly. The server streams text and tool calls back to the client.

The v0.2.0 worker generates one reply at a time. This development branch adds [experimental concurrent inference](docs/concurrency.md) for up to four independent clients sharing one model. Set `REDGUM_CONCURRENT=1` before starting the worker to try it. The adapter accepts four simultaneous POST requests and returns HTTP 429 when all four are busy.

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

**To finish the v0.2.0 build**, follow the [native migration guide](docs/native-precision.md#reproducing-the-migration) to create `core.rgm`, `dense.rgd` and `engram.rge` in `$REDGUM_DIR/native`. Keeping both checkpoints requires another 474 GiB plus working space. The single-drive option permanently consumes the original checkpoint. We verified migration from an existing RAD and the full draft conversion. A [fresh main RAD conversion](docs/conversion.md) still needs an end-to-end test.

### Start the server

With both GPUs idle, run the checks and start the worker in one terminal. The launcher detects the native profile from `core.rgm`. For a complete v0.1.0 checkpoint, leave `REDGUM_MODEL` unset to load `main.rad`.

```bash
export REDGUM_DIR="$PWD/build/model"
export REDGUM_MODEL="$REDGUM_DIR/native/core.rgm"
scripts/serve.sh check
scripts/serve.sh worker
```

Wait for `HTTP ready`, then start the adapter from the repository root in a second terminal.

```bash
REDGUM_DIR="$PWD/build/model" scripts/serve.sh adapter
```

Use **`http://127.0.0.1:18082/v1`** and model ID **`deepseek-v4.1-flash-1214`**. The [client guide](docs/clients.md) covers OpenCode, Aider, Codex CLI and Claude Code through OpenAI Chat Completions, OpenAI Responses and Anthropic Messages.

To test the server from a third terminal, send a short request.

```bash
curl -fsS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Reply with only OK"}],"temperature":0,"max_tokens":8}'
```

Both services bind to loopback without authentication. Keep the worker's port 18081 private. For remote access, use a protected tunnel or authenticated gateway to the adapter.

## Licence and credits

Redgum is licensed under [MIT](LICENSE). See [NOTICE](NOTICE). Model weights are distributed separately. The model, tokenizer and third-party tools retain their own terms.

Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) for the model and reference implementation. Our checkpoint converter builds on [Radiance](https://codeberg.org/StillDeadcode/radiance) and [Hero422's MXFP4 work](https://codeberg.org/Hero422/radiance/commit/8e0524c107197997137c91d12e1d15d702a24749). [Saber Engine](https://github.com/GGZ14/saber-engine) informed our two-GPU experiments.
