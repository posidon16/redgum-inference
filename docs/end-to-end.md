# Standalone inference validation

On 19 December 2026 we tested a fresh build of Redgum on the [reference system](../README.md#reference-system). The comparison uses saved measurements and responses from the earlier early176a deployment on the same host. The runs took place at different times, so small speed differences cannot be attributed to the Q5 change.

## What ran

We copied the standalone source, Makefile, tests, profiles and server into an empty directory, then built the worker there. The executable matched the worker from the [reproducibility checks](reproducible-build.md) byte for byte. We verified the running worker path and used the standalone Python frontend and loopback OpenCode adapter. The test used an empty build cache and generated its own packed DSpark file on NVMe.

The [dual R9700 profile](../profiles/dual-r9700.sh) used 28 CPU workers, 2,464 GPU expert slots, four NUMA nodes and a 262,144-token budget. We used the same preconverted main checkpoint, DSpark sidecar and 1214 tokenizer as the reference. This tests inference from prepared files. It leaves conversion from upstream weights untested.

When switching servers, allow the GPU driver to release the previous process’s allocations. Our first preflight stopped before inference. On retry, the first card went from 6.6 GiB free immediately after shutdown to 31.8 GiB free two seconds later. The benchmark launcher waited for at least 31 GiB free per card before starting the worker.

## Measurements

We ran one request at a time. The mixed suite used the same 35 prompts twice, with greedy decoding and prefix reuse disabled. Each request checked the rendered token IDs against a frozen hash, the reported input count, zero reuse, a valid stop reason and clean stream termination. Each pass timed 12,957 generated tokens after the first token. The pooled rate divides all timed tokens by summed decode time. It includes stalls.

We measured CPU use from the inference service control group, including the Python frontend and worker. We divided cumulative CPU seconds by elapsed time across the two suite windows, including prefill. The client ran outside the group. Memory and driver counters were sampled roughly four times per second.

We measured native prompt processing with two fixed inputs, alternating code and tool requests in three blocks of five pairs. We excluded one extra code request before the first block and one before the third. The first of these was the first inference after loading the model. All requests disabled prefix reuse. Prompt rate uses summed input tokens divided by summed worker prompt time.

OpenCode timings run from the local HTTP request to the first nonblank streamed text or structured tool call. They include rendering and serving overhead. A client on another computer will also incur network and UI latency. The primary measurements combine four fixed and four varied conversations, each with five new chats and six follow-ups. Each conversation also tests resuming after switching away. We measured four more varied conversations separately to examine sensitivity to the mix.

## Mixed generation and resource use

| Measurement | Saved early176a | Standalone Redgum |
|---|---:|---:|
| First pass, generated tokens/s | 60.12 | 60.22 |
| Second pass, generated tokens/s | 60.60 | 60.39 |
| Pooled, 25,914 timed tokens | 60.36 | 60.30 |
| Mean logical CPU cores across both passes | 15.22 | 15.19 |

Standalone throughput was 0.10% below the reference. Both passes reproduced the saved responses, finish reasons and token counts for all 35 requests. The fixture also carries much older expected hashes. Only five match per pass on either build. We compared the actual response records with both saved early176a passes.

The mixed suite includes six longer inputs per pass. Their aggregate input count divided by time to first streamed text was 1,199.62 and 1,223.96 tokens/s. These inputs and the client timing differ from the separate native code and tool measurements below.

In the first suite the two GPU process eviction counters advanced by 2.46 and 2.40 seconds. In the second they advanced by 0.23 seconds each. These counters may overlap across cards and with other work. They do not measure lost wall time directly.

Peak memory charged to the inference service was 234.97 GiB. The host retained at least 14.56 GiB of available RAM during sampling. The minimum free VRAM was 332 MiB and 498 MiB on the two cards. Swap was disabled for this service. The highest SSD reading during inference was 66.85 °C. This configuration leaves little room for other GPU workloads.

## First request and prompt processing

| Measurement | Saved early176a | Standalone Redgum |
|---|---:|---:|
| First visible text after loading, 9,024-token code request | 9.82 s | 13.38 s |
| Repeated uncached code, 9,024 tokens, pooled | 1,268.42 tokens/s | 1,259.21 tokens/s |
| Repeated uncached tools, 8,229 tokens, pooled | 1,320.76 tokens/s | 1,316.31 tokens/s |
| OpenCode code request, zero reuse, median of three | 7.13 s | 7.20 s |
| OpenCode structured tool call, zero reuse, median of three | 6.80 s | 6.87 s |

The standalone process took about 274 seconds from launch to healthy, including preparation of its private cache. The first code request took a further 13.38 seconds to produce text. That observation comes from a single startup per build. The cause of the difference is unresolved. Across the 30 timed requests, the slowest code prompt ran at 1,178 tokens/s and the slowest tool prompt at 1,267 tokens/s. We evaluated the 1,200 tokens/s target using pooled throughput for each input.

The HTTP code test uses a separate 9,014-token question. The tool test waits for a complete structured call. Neither time is directly comparable to native prompt processing time.

## Prefix cache and context

| Local OpenCode request | Count | Median first visible output | 95th percentile |
|---|---:|---:|---:|
| New chat sharing a warm system and tool prefix | 40 | 182 ms | 300 ms |
| Follow-up in the active chat | 48 | 207 ms | 275 ms |
| Resume after switching chats | 8 | 206 ms | 229 ms |

Percentiles use the nearest rank. The first request that populated each prefix is excluded from these three categories. Changing the system prompt or tool definition invalidated reuse as expected. The isolation test also recovered the original conversation after switching back.

Across all eight varied conversations, the median of 48 varied follow-ups was 234 ms, compared with 253 ms in the reference. The standalone 95th percentile was 282 ms, so individual turns can still exceed 250 ms. Across all 12 conversations, including fixed and varied tests, the median follow-up took 209 ms.

At the context limit the worker accepted 262,136 input tokens with eight positions reserved for output. It rejected a nine-position reservation for the same input with HTTP 400. The retrieval answer was correct from scratch (235.37 seconds to first visible text, 1,115 prompt tokens/s), on an exact repeat (193 ms) and after a branch or interruption (1.74 seconds each, 262,016 tokens reused). This checks short-answer retrieval. Sustained generation at 256K remains unmeasured.

## Correctness and limits

- All six targeted checks passed, covering CSV generation, arithmetic, multi-turn recall, Unicode, JSON and state reset.
- All 272 cache and boundary records matched the reference on answers, input sizes, reuse counts and HTTP status where applicable. These include seeded sampling, edits, interrupted histories, role changes and matching cached against fresh continuations.
- All 175 recorded OpenCode fixtures matched the saved text, normalized tool calls and usage. We also checked streaming and non-streaming tool round trips before and after the chat trials. The client supplied simulated tool results. No external tools ran.
- Closing a stream during generation on each interface left the worker able to serve the next request. The two recovery requests returned the expected answer in 309 ms and 254 ms respectively.

This is a regression test against a saved deployment on one host. It cannot establish general model accuracy, portability to other hardware or performance under concurrent load. The benchmark clients and frozen inputs remain outside this repository pending provenance review. These hashes identify the local artifacts for comparison. The worker hash depends on the installed SDK path.

| Artifact | SHA-256 |
|---|---|
| Standalone worker | `48e8b19e0ab92b3e511b04a80ae13442c2c40d886e8b6ee6148f200035f55816` |
| Frozen mixed input suite | `b4c0fdeee1fba129f1d67da60588c2f61fe9d6b8dcca90f154c2b38f77eadcc9` |
