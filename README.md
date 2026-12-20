# Redgum

Redgum runs [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on a Linux workstation with two 32 GB AMD Radeon AI PRO R9700s. We built it to use as a local coding assistant. On our machine it writes about **60 tokens a second** and handles conversations up to **256K tokens**, including screenshots.

The question that started this project was how to run a **642 GiB model on 64 GiB of VRAM**. The trick is that DeepSeek only uses part of the model for each token. Redgum keeps the busiest parts on the GPUs, runs other experts on the CPU and reads a large lookup table from an NVMe drive. That makes the CPU, RAM and SSD just as important to the build as the graphics cards.

[Check your hardware](docs/hardware.md) · [Prepare the model](docs/conversion.md) · [Connect a coding assistant](docs/clients.md) · [Benchmarks](#benchmarks)

## What it's like to use

Say a test fails and the error is in a screenshot. Attach the image and ask your assistant to find the failing assertion. Redgum can read the screenshot, ask the assistant to open the relevant file and use the result to suggest a fix. Your assistant controls which tools run. You can send another screenshot in the same conversation.

We tested screenshots with OpenCode and Aider over OpenAI Chat Completions, Codex CLI over OpenAI Responses, and Claude Code over Anthropic Messages. The server supports streaming and tool calls. Each request needs the conversation history. The [client guide](docs/clients.md) covers the supported features and limitations of each API.

**Can two people use it at once?** They can connect and submit requests. Redgum generates one reply at a time. The API accepts up to four simultaneous POST requests, so three can wait while one generates. A fifth gets HTTP 429. A long request can hold up a short one, and switching chats can evict cached work. See [what parallel generation would require](docs/hardware.md#concurrency).

## Benchmarks

If you mostly work in one chat, the most useful number is how long it takes for the next reply to start. On our machine that was about **0.2 seconds** after warm-up. The first request with a fresh conversation prefix took **7.09 seconds**. Redgum has to read the uncached input before it can start answering.

| What we measured | Text only | Image support enabled |
|---|---:|---:|
| Generating replies across 70 mixed requests | 60.30 tokens/s | 60.13 tokens/s |
| Reading 9,024 tokens of code without cache reuse | 1,259 tokens/s | 1,256 tokens/s |
| Reading an uncached 8,229-token tool prompt | 1,316 tokens/s | 1,313 tokens/s |
| First text or tool call in a new chat with a shared prefix cached | 182 ms | 187 ms |
| First text or tool call on a follow-up in the active chat | 207 ms | 206 ms |
| Average CPU use during the mixed runs | 15.19 logical cores | 15.13 logical cores |

Both columns use text requests, one at a time. We ran 35 prompts twice with greedy decoding and timed 25,914 generated tokens after the first token of each reply. The prompt rates measure the worker. Chat times are medians measured through the local HTTP API. They exclude network travel to another computer.

### How long does a screenshot take?

We sent 18 different terminal screenshots twice each. Redgum read the correct error code in all 36 replies. The table shows median times for short, three-token replies.

| Image size | Images | Image encoding alone | Full first reply | Full reply on an exact repeat |
|---|---:|---:|---:|---:|
| 640 × 480 | 3 | 81 ms | 2.12 s | 97 ms |
| 1280 × 720 | 3 | 224 ms | 2.99 s | 99 ms |
| 1920 × 1080 | 12 | 488 ms | 3.69 s | 109 ms |

The full time includes image preparation, reading the prompt and generating the answer. Three of the twelve 1080p images took over 500 ms to encode. A different question about the same image can still require more prompt processing.

At the 256K limit, Redgum recovered two numbers from a screenshot at the start of a 262,136-position prompt with eight positions left for output. A cold read took about **four minutes** in each of two runs. An exact repeat took 208 ms to first text. We haven't measured sustained generation speed at that length.

[Text benchmark methods](docs/end-to-end.md) · [Vision measurements and caveats](docs/vision-results.md) · [Screenshot test](tests/vision_screens.py)

## How it works

Redgum has a Python API server and a C++20 worker with HIP kernels. Here's what happens when you send a message.

1. **Read the new part of the conversation.** The [prefix cache](src/prefix_cache.hpp) finds where the prompt diverges from the previous turn. The [vision encoder](vision/encoder.hip) turns new screenshots into embeddings using 256 MiB of borrowed GPU workspace.
2. **Look up recent token sequences.** DeepSeek's Engram table takes about 366 GiB on disk. Redgum [reads the rows it needs](src/engram_reads.hpp) while the CPU and GPUs work on the rest of the prompt.
3. **Run every expert the model selects.** Each of the 40 main layers picks six of 384 routed experts and also runs a shared expert. The default [placement](src/chat_placement.hpp) starts with 2,464 routed experts on the GPUs and 12,896 in host RAM. Their original MXFP4 weights and scales are preserved. Engram uses BF16, and dense projections use a mix of Q5, Q6 and Q8.
4. **Check several possible next tokens together.** During greedy generation, [DSpark](src/draft_policy.hpp) drafts tokens when it's likely to save time. The main model [checks them](src/block_trial.hpp) and keeps the matching prefix. With a nonzero temperature, Redgum samples directly from the main model.

## Reference system

We tested two **R9700s**, an **EPYC 7642** configured with four NUMA nodes, **256 GB RAM** and a **1 TB NVMe SSD**. The profile uses 28 CPU workers. At peak we had just 329 MiB and 499 MiB of free VRAM on the two cards.

**v0.1.0 is a developer preview for this hardware.** CPU numbering, memory placement and the SSD temperature sensor are specific to this setup. Read the [hardware guide](docs/hardware.md) before downloading hundreds of gigabytes. Other configurations are untested.

## Build the worker

Start in the repository root on the model SSD. Install the [system dependencies](docs/hardware.md#software) first. The installer builds the worker and sets up a Python environment under `build/`. It leaves your running services alone.

```bash
export SDK=/opt/rocm
scripts/install.sh --vision --converter
scripts/serve.sh hardware
```

Omit `--vision` for text only. Omit `--converter` if you already have a matching RAD1 v2 checkpoint and DSpark draft. The [conversion guide](docs/conversion.md) walks through a small test before the full download. We verified the complete draft conversion and checked the main model layout against the deployed checkpoint. A fresh end-to-end rebuild of the 642 GiB main file with these scripts is still outstanding.

### Start the server

Once the [model files](docs/conversion.md#what-you-get) are ready, run the worker in one terminal. For [screenshot input](docs/vision.md), also export `REDGUM_VISION` with the path to the extracted vision file.

```bash
export REDGUM_DIR="$PWD/build/model"
scripts/serve.sh check
scripts/serve.sh worker
```

Wait for `HTTP ready`, then start the API adapter from the repository root in a second terminal.

```bash
REDGUM_DIR="$PWD/build/model" scripts/serve.sh adapter
```

Point your [coding assistant](docs/clients.md) at **`http://127.0.0.1:18082/v1`** with model ID **`deepseek-v4.1-flash-1214`**. To try a first request from a third terminal, run

```bash
curl -fsS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Reply with only OK"}],"temperature":0,"max_tokens":8}'
```

Both services listen on loopback without authentication. Keep the internal port 18081 private. For a client on another computer, use a protected tunnel or authenticated gateway to the adapter. Stop the adapter and then the worker with Ctrl+C. Allow time for the driver to release GPU memory.

## License and credits

Redgum is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE). The repository contains no model weights. The model, tokenizer and third-party tools have their own terms.

Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) for the model and reference implementation. Our conversion tooling builds on [Radiance](https://codeberg.org/StillDeadcode/radiance) and [Hero422's MXFP4 work](https://codeberg.org/Hero422/radiance/commit/8e0524c107197997137c91d12e1d15d702a24749). [Saber Engine](https://github.com/GGZ14/saber-engine) informed our two-GPU experiments.
