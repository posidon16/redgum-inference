# Redgum

Redgum is a local inference engine for [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). We built it to run a coding assistant on a single Linux workstation. On our machine it generates **60 tokens/s**, reads code at **1,259 tokens/s** and supports a **256K context**.

The main checkpoint takes up **642 GiB** on disk. Our two GPUs have **64 GiB of VRAM** between them. Redgum makes that work by splitting computation across the GPUs and CPU, keeping most of the model’s specialised networks (called experts) in system RAM and reading a 366 GiB lookup table from NVMe as needed.

### Reference system

| Component | Hardware we used |
|---|---|
| GPUs | 2 × AMD Radeon AI PRO R9700, 32 GiB each (`gfx1201`) |
| CPU | AMD EPYC 7642, 48 cores, 96 threads, four NUMA nodes |
| Memory | 256 GB RAM |
| Storage | 1 TB NVMe SSD for the model, draft and runtime cache |

This is the setup we tested for v0.1.0. CPU placement and SSD temperature monitoring depend on the machine's layout. Check the [hardware guide](docs/hardware.md) before downloading the model.

## Benchmarks

We ran the text-only build on the system above, one request at a time. The generation test used 35 different prompts twice, with greedy decoding and prompt reuse disabled.

| Workload | Result |
|---|---:|
| Generation across 70 replies, 25,914 timed tokens | **60.30 tokens/s** |
| Processing 9,024 tokens of code, uncached | **1,259 tokens/s** |
| Processing an 8,229-token tool prompt, uncached | **1,316 tokens/s** |
| New chat with the system prompt and tools already cached | **182 ms** to first output |
| Follow-up in the active chat | **207 ms** to first output |
| Average CPU use during the mixed workload | 15.19 logical cores |
| Peak service memory | 234.97 GiB |

Prompt rates measure how quickly the worker reads input. Generation speed excludes the first token of each reply. Chat times are medians from the local HTTP request to the first visible text or complete tool call. For comparison, an uncached 9,014-token OpenCode request took **7.20 seconds** to show its first text.

**At 256K context**, Redgum correctly retrieved an answer from 262,136 input tokens with eight positions reserved for output. The first read took 235 seconds. Repeating the same request took 193 ms. We haven't measured sustained generation speed at that length.

[Full benchmark results and methodology](docs/end-to-end.md) · [Additional tests with optional image input](docs/vision-results.md)

## How it works

A Python server handles the client APIs. A C++20 worker runs the model using CPU threads and HIP kernels on both GPUs. The worker stays loaded between requests.

```mermaid
flowchart TB
    client["Coding assistant"] <-->|"Requests and streamed replies"| api["Python API server"]
    api <-->|"Tokens"| worker["C++20 inference worker"]
    worker <--> cache["Prefix cache<br/>Saved attention state"]
    worker <--> model["DeepSeek V4.1 Flash<br/>40 transformer layers"]
    worker <--> draft["DSpark<br/>Draft tokens"]
    model <--> gpu["Two R9700 GPUs<br/>Attention and experts"]
    model <--> cpu["EPYC and host RAM<br/>Experts and data transfers"]
    cpu <-->|"Engram lookups"| ssd[("NVMe SSD<br/>366 GiB lookup table")]
    classDef engine fill:#154638,stroke:#246750,color:#ffffff
    classDef hardware fill:#e1f1eb,stroke:#478573,color:#113c32
    class worker,model engine
    class gpu,cpu,ssd hardware
```

1. **Find what changed.** The [API adapter](server/adapter.py) formats the conversation and tools, then sends token IDs to the worker. The [prefix cache](src/prefix_cache.hpp) restores attention state for the matching part of the conversation. This is why a follow-up can start quickly even in a long chat.
2. **Read the prompt.** The [prompt processor](src/prompt.hpp) handles new input in chunks of up to 16,384 tokens. Recent token sequences determine which rows of DeepSeek's Engram table are needed. [Background readers](src/engram_reads.hpp) fetch those rows from the SSD while other computation continues.
3. **Split the work.** In each of the 40 layers, the model picks six of 384 experts for the current token. Redgum runs all six plus a shared expert. Initially, 2,464 routed experts live on the GPUs and 12,896 in host RAM. [Placement](src/chat_placement.hpp) adapts to the experts used by the conversation. The GPUs handle attention and dense projections while the CPU and GPUs share expert computation. Routed weights retain their original MXFP4 values and scales. Engram uses BF16 and dense projections use a mix of Q5, Q6 and Q8.
4. **Generate the reply.** During greedy decoding, [DSpark](src/draft_policy.hpp) can propose up to five tokens ahead. The [main model](src/block_trial.hpp) checks them together and keeps the matching sequence. With a nonzero temperature, the main model samples directly. The server streams text and tool calls back to the client.

Several clients can connect, but the worker generates **one reply at a time**. The adapter accepts up to four simultaneous POST requests. Further requests receive HTTP 429 until a slot opens. See [concurrency](docs/hardware.md#concurrency).

## How to build it

### Build the worker

Install the [system dependencies](docs/hardware.md#software) and run these commands from the repository root on the model SSD. Set `SDK` to your ROCm installation.

```bash
export SDK=/opt/rocm
scripts/install.sh --converter
scripts/serve.sh hardware
```

The installer builds the worker and CPU converter and creates a Python environment under `build/`. For [optional screenshot input](docs/vision.md), add `--vision` to the install command. If you already have [matching RAD1 v2 files](docs/conversion.md#what-you-get), omit `--converter` and skip to the server instructions.

### Prepare the model

Allow about **745 GiB free** for an online conversion. Start with a small test that checks the model layout and converts two tensors.

```bash
source build/venv/bin/activate
export REDGUM_DIR="$PWD/build/model"
python tools/conversion/convert.py smoke --tools build/conversion --output "$REDGUM_DIR"
```

After the test passes, the following command downloads about **475 GiB** and builds the main checkpoint and DSpark draft in batches.

```bash
python -u tools/conversion/convert.py all --tools build/conversion --output "$REDGUM_DIR"
```

**Developer preview limitation.** We verified the full draft conversion and checked all five main-model batch layouts against the deployed checkpoint. A fresh end-to-end conversion of the main file with these scripts is still outstanding. The [conversion guide](docs/conversion.md) covers existing downloads, disk use and recovery.

### Start the server

With both GPUs idle, run the checks and start the worker in one terminal.

```bash
export REDGUM_DIR="$PWD/build/model"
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

Redgum is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE). Model weights are distributed separately. The model, tokenizer and third-party tools retain their own terms.

Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) for the model and reference implementation. Our checkpoint converter builds on [Radiance](https://codeberg.org/StillDeadcode/radiance) and [Hero422's MXFP4 work](https://codeberg.org/Hero422/radiance/commit/8e0524c107197997137c91d12e1d15d702a24749). [Saber Engine](https://github.com/GGZ14/saber-engine) informed our two-GPU experiments.
