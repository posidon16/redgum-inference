# Redgum

**Local DeepSeek V4.1 Flash 1214 inference on two AMD Radeon AI PRO R9700s.**

Redgum is a C++20 and HIP inference engine for a single interactive user. It splits the work across two GPUs, an EPYC CPU and an NVMe SSD. It supports a **256K context**, native MXFP4 routed experts, speculative decoding and optional screenshot input.

On the reference machine, Redgum generated **60.13 tokens/s** across 70 mixed text requests with vision enabled. On a repeated 9,024-token code prompt with cache reuse disabled, it averaged **1,256 tokens/s**. A warmed follow-up took **206 ms** to show the first text or tool call.

[Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Build](#build-the-worker) · [Vision](docs/vision.md) · [Coding assistants](docs/clients.md)

> **Developer preview.** You can build and check the worker without model weights. Running inference requires a prepared RAD1 v2 checkpoint and matching DSpark draft. This repository includes the vision weight extractor. The main checkpoint converter and model files are not included.

## What you can do

Attach a screenshot of a failing test, ask your coding assistant to find the relevant code, then send a second screenshot to check the fix. Redgum reads images alongside text and streams replies or function calls. Your client decides which tools to run and returns their results.

| Interface | Local endpoint | Tested with screenshot input |
|---|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` | OpenCode, Aider |
| OpenAI Responses | `POST /v1/responses` | Codex CLI |
| Anthropic Messages | `POST /v1/messages` | Claude Code |

All four clients read the expected and actual values from an attached test failure. Separate SDK tests covered streaming, token accounting and tool calls with screenshots in the results. The APIs implement stateless subsets. Send the complete conversation on each turn. See [client configurations and tested versions](docs/clients.md).

## Benchmarks

### Text generation and prompt processing

We tested one request at a time on the [reference system](#reference-system). Both builds used the same text weights and full expert routing. The vision column measures text requests with image support enabled.

| Measurement | Text-only build | Vision enabled |
|---|---:|---:|
| Mixed generation, greedy decoding | 60.30 tokens/s | **60.13 tokens/s** |
| Code prompt, 9,024 tokens, no reuse | 1,259 tokens/s | **1,256 tokens/s** |
| Tool prompt, 8,229 tokens, no reuse | 1,316 tokens/s | **1,313 tokens/s** |
| New chat with a cached system and tool prefix, median | 182 ms | **187 ms** |
| Follow-up in the active chat, median | 207 ms | **206 ms** |
| Average logical CPU cores used during mixed runs | 15.19 | **15.13** |

The generation test ran 35 prompts twice with prefix reuse disabled. We timed 25,914 generated tokens after the first token of each response. All 70 responses matched the saved reference for text, token counts and finish reasons. The two builds ran at different times. The observed throughput difference was 0.29%.

Prompt rates measure the worker processing new input. Chat latency includes local HTTP and formatting through the first visible text or complete tool call. The vision build took a median **7.09 seconds** to populate a fresh conversation prefix. Once warm, the 95th percentiles were 290 ms for new chats and 277 ms for follow-ups.

[Text benchmark methodology](docs/end-to-end.md) · [Vision build results and limitations](docs/vision-results.md)

### Screenshots and long context

We generated 18 terminal screenshots with different error codes and submitted each one twice. Redgum returned the correct code in all 36 replies. Each complete response contained three generated tokens.

| Screenshot | Unique images | Median worker encode | Median complete response | Median exact repeat |
|---|---:|---:|---:|---:|
| 640 × 480 | 3 | 81 ms | 2.12 s | 97 ms |
| 1280 × 720 | 3 | 224 ms | 2.99 s | 99 ms |
| 1920 × 1080 | 12 | 488 ms | 3.69 s | 109 ms |

Encoding covers the worker's image transfer, encoder and projection. Complete responses also include HTTP, CPU preprocessing, language-model prompt processing and generation. Three of twelve 1080p images took over 500 ms to encode. The slowest took 555 ms.

At **262,136 input positions** with eight reserved for output, Redgum correctly recalled two numbers from a screenshot at the start of the prompt. Uncached runs took 237 and 241 seconds to first visible text. An immediate repeat with the full prompt cached took 208 ms. Switching conversations can evict that history. Sustained generation speed at a full 256K context remains unmeasured.

[Image workflows](tests/vision_workflows.py) · [Screenshot benchmark](tests/vision_screens.py) · [Long-context test](tests/vision_bench.py)

## How it works

The prepared checkpoint occupies about **642 GiB** on disk. The two graphics cards have **64 GiB** of VRAM between them. Redgum keeps different parts of the model where they can be used efficiently.

```mermaid
flowchart TD
    client["Coding assistant"] <-->|"Text, screenshots and tool calls"| adapter["Python API adapter"]
    adapter <-->|"Token IDs and image data"| worker["C++20 worker"]
    worker -->|"Schedule work"| cpu["EPYC CPU and host RAM"]
    worker -->|"Launch HIP kernels"| gpu["Two R9700 GPUs"]
    ssd["NVMe SSD"] -->|"Requested Engram rows"| cpu
    cpu <-->|"Expert weights and partial results"| gpu
```

1. **Route each token.** Each of 40 layers has 384 routed experts. The router selects six of them. A shared expert also runs on every token. The reference [placement profile](profiles/expert-order.txt) starts with 2,464 expert slots on the GPUs and 12,896 experts in host RAM. [Placement](src/chat_placement.hpp) can change as the workload changes. Every selected expert still runs.
2. **Read only the needed Engram rows.** About 366 GiB of the main checkpoint is an n-gram lookup table. [Read workers](src/engram_reads.hpp) fetch rows indexed by recent tokens while other computation proceeds.
3. **Process new input.** The [prompt runner](src/prompt.hpp) works in chunks of up to 16,384 tokens. The [prefix cache](src/prefix_cache.hpp) restores matching attention state so a follow-up can skip earlier input. Image identity, geometry and position participate in matching.
4. **Verify draft tokens.** For greedy generation, [DSpark](src/draft_policy.hpp) proposes several tokens when doing so is worthwhile. The [target model](src/block_trial.hpp) checks them together and accepts a matching prefix. Nonzero-temperature sampling uses direct target decoding.
5. **Read images when present.** The [32-layer vision encoder](vision/encoder.hip) and projector turn images into model embeddings. The encoder borrows 256 MiB of existing GPU workspace and streams weights layer by layer. The worker reuses that memory for text processing between images.

The routed experts retain native MXFP4 weights. Activations and Engram rows use BF16. Dense projections use the checkpoint's Q5, Q6 and Q8 formats.

## Reference system

| Component | Tested configuration |
|---|---|
| GPUs | 2 × AMD Radeon AI PRO R9700, 32 GiB each, `gfx1201` |
| CPU | AMD EPYC 7642, four NUMA nodes, 28 configured CPU workers |
| Memory | 256 GB installed, 235.41 GiB peak service memory during the mixed vision runs |
| Storage | 1 TB NVMe SSD, including the main checkpoint, draft and runtime cache |
| Software | Linux, GNU Make, host Clang 18.1.3, ROCm HIP toolchain and Python 3.11+ |

The [dual R9700 profile](profiles/dual-r9700.sh) assumes this CPU topology. The worker monitors `/sys/class/nvme/nvme0`. Check the drive mapping before starting. During the mixed runs, free VRAM fell to 329 MiB and 499 MiB on the two cards. Start with both GPUs idle. Other hardware configurations are unverified.

## Build the worker

Use a C++20 host `clang++` on your `PATH` and a ROCm SDK with `lib/llvm/bin/clang++` targeting `gfx1201`. Adjust the SDK path for your installation. Run from the repository root.

```bash
export SDK=/opt/rocm
make -j1
python3 tests/check_package.py
```

This builds `build/bin/worker` and checks the placement order without loading weights. The Python frontend manages the worker over a private pipe. For clean rebuilds and GPU kernel tests, see [build verification](docs/reproducible-build.md).

### Run with prepared weights

You need the following files for [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

| Input | Reference size | Purpose |
|---|---:|---|
| Main RAD1 v2 checkpoint | 641.87 GiB | Text model including Engram |
| Matching DSpark draft file | 7.92 GiB | Speculative generation |
| Original `tokenizer.json` and `chat_template.jinja` | — | Prompt rendering |
| Optional `vision.safetensors` | 926 MiB | Encoder, projector, image markers and visual routing biases |

The [checkpoint reader](src/model.hpp) expects a specific RAD1 v2 layout. Raw Hugging Face shards and GGUF files cannot be passed directly to the worker. Install `numactl` and allow room for a writable `build/cache` on the model SSD. The packed draft cache used about 6.72 GiB.

For text only, install [requirements.txt](requirements.txt) in a Python environment. For image input, follow [vision setup](docs/vision.md#prepare-the-optional-weights) to install the additional dependencies and extract the original-precision tensors from selected shard ranges.

[Start the worker and adapter](docs/vision.md#start-on-the-reference-machine) with the prepared files. Leave `REDGUM_VISION` unset for text only. The adapter's API base URL is `http://127.0.0.1:18082/v1`. Use model ID `deepseek-v4.1-flash-1214`.

```bash
curl -fsS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Reply with only OK"}],"temperature":0,"max_tokens":8}'
```

Both services bind to loopback and have no authentication. Keep them private. For a client on another machine, use a protected tunnel or an authenticated gateway. Screenshots must be inline PNG, JPEG or WebP data. Redgum accepts up to eight images per request.

## License and credits

Redgum is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE). Model weights, tokenizer assets and third-party dependencies retain their own terms.

[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) provides the model and reference implementation. We used [Radiance](https://codeberg.org/StillDeadcode/radiance) and [Hero422's MXFP4 work](https://codeberg.org/Hero422/radiance/commit/8e0524c107197997137c91d12e1d15d702a24749) to prepare and evaluate the reference checkpoint. [Saber Engine](https://github.com/GGZ14/saber-engine) informed our two-GPU experiments. Redgum runs its own worker and API server.
