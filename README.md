# Redgum

Redgum is a local inference engine for [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). It keeps **the model’s original weight precision**. On two AMD Radeon AI PRO R9700s and an EPYC 7642, we measured **about 60 tokens/s** for one user at temperature 1.0 with medium thinking. Up to four conversations can share one copy of the model and a **256K context pool**.

All 15,360 routed experts keep their **MXFP4** weights and scales. The dense projections, shared experts and Engram lookup table keep their **MXFP8** values and scales. The token embeddings and output head stay in **BF16**. Redgum [checks the weights against the original files](docs/native-precision.md#source-recovery-and-verification) and applies no additional weight quantisation.

The main checkpoint takes **473.63 GiB** on disk, down from 641.87 GiB in v0.1.0. The two GPUs share the work with the CPU. Redgum keeps frequently used experts in the GPUs’ **64 GiB of combined VRAM**, holds the remaining experts in system RAM and reads rows from the **195.32 GiB** Engram table on NVMe as needed.

**New in v0.5.0** · Redgum reads long prompts faster. In our 256K writing test, processing 261,888 input tokens took **181 seconds**, down from **251 seconds** on v0.4.0. That saves about 70 seconds before generation starts. We also fixed a case where a short side question could clear the cached history of the main chat.

> **Upgrading from v0.4.0?** Keep your existing model files and client settings. [Rebuild and restart both services](#upgrading-from-v040). Chat still defaults to temperature 1.0, top-p 1.0 and medium thinking. Concurrent generation remains opt-in.

### Reference system

| Component | Hardware we used |
|---|---|
| GPUs | 2 × AMD Radeon AI PRO R9700, 32 GiB each (`gfx1201`) |
| CPU | AMD EPYC 7642, 48 cores, 96 threads, four NUMA nodes |
| Memory | 256 GB RAM DDR4 2400 ECC |
| Storage | 1 TB NVMe SSD for the model, draft and runtime cache |

CPU placement and SSD temperature monitoring depend on the machine's layout. Check the [hardware guide](docs/hardware.md) before downloading the model.

## Benchmarks

### One user

| Workload | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|
| 35 mixed prompts, greedy, thinking off | 979 | 62.86 |
| 35 mixed prompts, temperature 1.0, thinking off | 985 | 62.08 |
| Four prompts, medium thinking, 512-token limit | 59 | 58.93 |
| Four shorter tasks, medium thinking, up to 2,048 tokens | 57 | 66.51 |
| Full 256K context, prose, greedy | 1,450 | 42.11 |

Generation rates count reasoning and answer tokens after the first token of each reply. Prompt rates include setup work, which takes a larger share of the time on short inputs.

Both medium-thinking tests used temperature 1.0 and top-p 1.0. With a 512-token limit, 11 of the 12 prompt and seed combinations used the entire allowance for reasoning. On the shorter tasks with 2,048 tokens available, all 12 finished naturally. The median wait was **1.05 seconds** for the first streamed text, **4.83 seconds** for the first visible answer and **6.38 seconds** for the complete reply.

### Concurrent generation

| Active clients | Mean tokens/s per client | Combined tokens/s |
|---|---:|---:|
| 1 | 60.36 | 60.36 |
| 2 | 32.11 | 64.22 |
| 3 | 21.48 | 64.45 |
| 4 | 19.00 | 76.01 |

We used the optional adaptive scheduler, temperature 1.0, medium thinking and the original seeds. One client ran the four prompts in sequence. For multiple clients, we counted only the time when everyone was generating. In this test all 512 tokens went to reasoning.

For a measure that includes the wait for the final answer, we also ran four shorter tasks together with up to 2,048 tokens each. All 32 replies across eight groups finished naturally. From the first request to the last completion, Redgum averaged **61.69 generated tokens/s combined**, including time spent reading the prompts. A stream can pause while another request starts.

[All 40 combinations of temperature, thinking and client count](docs/concurrency.md#v050-results) · [Latency and trade-offs](docs/benchmarks-v0.5.0.md#streaming-with-four-clients) · [How to enable concurrency](docs/hardware.md#concurrency)

### Prompt processing compared with v0.4.0

We reran both versions on the same hardware with prefix reuse disabled. Each prompt used project files as background for a coding or writing task. The table shows **prompt tokens/s**. The largest prompt leaves 256 positions for the reply in the 262,144-token context.

| Input tokens | Code, v0.4.0 → v0.5.0 | Prose, v0.4.0 → v0.5.0 |
|---:|---:|---:|
| 9,216 | 1,306 → 1,412 | 1,295 → 1,398 |
| 36,864 | 1,305 → 1,392 | 1,295 → 1,396 |
| 128,000 | 1,246 → 1,514 | 1,244 → 1,509 |
| 261,888 | 1,047 → 1,456 | 1,043 → 1,450 |

At full context, Redgum processed **39% more prompt tokens per second** on both tasks. Generation speed stayed close to v0.4.0. Both versions produced identical output on all eight cases.

[Measurements and test commands](docs/benchmarks-v0.5.0.md) · [v0.3.0 vs v0.4.0 sampling results](docs/sampled-reasoning.md#same-prompts-and-seeds-on-both-versions) · [Earlier results](docs/concurrency.md#single-user-release-check)

## How it works

A Python server handles the client APIs. A C++20 worker runs the model using CPU threads and HIP kernels on both GPUs. The worker stays loaded between requests.

[![Redgum architecture showing the API server, inference worker, prefix cache, DeepSeek, DSpark and how the GPUs, CPU and SSD share the work](docs/architecture.svg)](docs/architecture.svg)

1. **Find what changed.** The [API adapter](server/adapter.py) formats the conversation and tools, then sends token IDs to the worker. The [prefix cache](src/prefix_cache.hpp) restores attention state for matching tokens. The [scheduler](server/scheduler.py) now tracks how much history the worker actually kept, so it can preserve the original conversation across a short side question when both fit.
2. **Read the prompt.** The [prompt processor](src/prompt.hpp) handles up to 16,384 tokens at a time. [Background readers](src/engram_reads.hpp) fetch the needed Engram rows from the SSD. For long prompts, the two GPUs [divide the work](src/index_split.hpp) of selecting which earlier positions each token should attend to.
3. **Split the work.** In each of the 40 layers, the model picks six of 384 experts for the current token. Redgum runs all six plus a shared expert. Initially, 2,384 routed experts live on the GPUs and 12,976 in host RAM. [Placement](src/chat_placement.hpp) adapts to the experts used by the conversation. The GPUs handle attention and dense projections while the CPU and GPUs share expert computation.
4. **Generate the reply.** [DSpark](src/draft_policy.hpp) guesses up to five tokens ahead. The [main model](src/block_trial.hpp) checks several positions together. For sampled replies, Redgum draws each token from the main model in order. At the first mismatch it sends the sampled token and discards the unused guesses. The worker [adjusts how far ahead to guess](docs/sampled-reasoning.md#how-sampled-verification-works). While the GPUs process attention, CPU threads start reading weights for the experts the model is likely to use next. The server streams reasoning, visible text and tool calls separately.

By default the worker generates one reply at a time. Enable [concurrent inference](docs/hardware.md#concurrency) to let the [scheduler](server/scheduler.py) group work from up to four clients. Each conversation keeps its own attention history, prefix cache and sampling state. The adapter accepts four simultaneous POST requests and returns HTTP 429 when all four are busy.

## How to build it

### Upgrading from v0.4.0

Keep your native checkpoint, DSpark draft, tokenizer and optional vision weights. Update the source, run `scripts/install.sh` with your usual `SDK` setting and [restart both services](#start-the-server). Add `--vision` if you use screenshots. No model conversion or client configuration changes are needed for a standard v0.4.0 setup.

### Upgrading from v0.2.0 or v0.3.0

Follow the [same rebuild steps](#upgrading-from-v040). Starting in v0.4.0, chat defaults to temperature 1.0 and medium thinking when the client leaves them unset. To keep greedy chat with thinking off, set `REDGUM_TEMPERATURE=0` and `REDGUM_REASONING_EFFORT=none` in both service environments.

Clients can [override either setting](docs/clients.md#generation-controls) per request. Setting temperature to 0 alone leaves thinking enabled. Reasoning counts towards the output limit, so allow space for the answer.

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

For concurrent generation, replace the last command with `REDGUM_CONCURRENT=1 scripts/serve.sh worker`. The default pool fits one 256K, two 128K or four 64K requests, including the reserved output tokens. To use the scheduler from the benchmarks, also set `REDGUM_ADAPTIVE=1` on the worker.

Wait for `HTTP ready`, then start the adapter from the repository root in a second terminal.

```bash
REDGUM_DIR="$PWD/build/model" scripts/serve.sh adapter
```

Use **`http://127.0.0.1:18082/v1`** and model ID **`deepseek-v4.1-flash-1214`**. The [client guide](docs/clients.md) covers OpenCode, Aider, Codex CLI and Claude Code through OpenAI Chat Completions, OpenAI Responses and Anthropic Messages.

Run this quick check from a third terminal. It disables thinking so the answer fits in eight tokens.

```bash
curl -fsS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Reply with only OK"}],"temperature":0,"reasoning_effort":"none","max_tokens":8}'
```

Both services bind to loopback without authentication. Keep the worker's port 18081 private. For remote access, use a protected tunnel or authenticated gateway to the adapter.

## Licence and credits

Redgum is licensed under [MIT](LICENSE). See [NOTICE](NOTICE). Model weights are distributed separately. The model, tokenizer and third-party tools retain their own terms.

Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) for the model and reference implementation. Our checkpoint converter builds on [Radiance](https://codeberg.org/StillDeadcode/radiance) and [Hero422's MXFP4 work](https://codeberg.org/Hero422/radiance/commit/8e0524c107197997137c91d12e1d15d702a24749). [Saber Engine](https://github.com/GGZ14/saber-engine) informed our two-GPU experiments.

Thanks to the community member who suggested per-request thinking and sampled DSpark verification, and to [wanga10000](https://github.com/wanga10000/redgum-inference/tree/7b6710a475bb2052db5dcf393341f40a5ffc31b3) for sharing experiments with two-client drafting, GPU scheduling and top-p sampling.
