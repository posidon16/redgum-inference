# Native vision validation

Tests on 20 December 2026 used two 32 GiB Radeon AI PRO R9700 cards, one EPYC 7642, 256 GB host RAM and the model NVMe. The candidate ran on loopback with the [reference profile](../profiles/dual-r9700.sh), 28 workers, 2,464 expert slots and a separate DSpark cache. The primary model, full routing, MXFP4 experts and 262,144-position context were unchanged. The [standalone text results](end-to-end.md) are the control. The text-only rollback point is commit `543ad6d`.

## Accuracy and isolation

The [extractor](../tools/extract_vision.py) fetched selected byte ranges of the official checkpoint. The resulting 306 tensors passed the [pinned checksum](vision.md#prepare-the-optional-weights). The BF16 input patches for two solid shapes and a code screenshot matched the upstream processor byte for byte.

The [reference test](../tests/check_encoder.py) compares features after all 32 encoder blocks and the learned projector. It uses upstream PyTorch on CPU and Redgum HIP on GPU. Redgum rounds the tiled softmax probabilities to BF16. Small numerical differences are expected. This comparison does not validate every language-model logit against a full upstream checkpoint.

For deterministic 6 by 8 synthetic patches, cosine similarity was 0.999984 and relative L2 error was 0.00654. For the 640 by 480 code screenshot these figures were 0.999315 and 0.03553. Eight CPU threads running the reference took 35.31 seconds on the screenshot. The standalone HIP test on GPU 1 took 155 ms on the first pass and a median of 77 ms on the next three. The CPU reference provides a correctness check and is not an optimized CPU benchmark.

The [17 workflow checks](../tests/vision_workflows.py) passed. They covered repeated attachments, conversation switches, reversed image order, text between images, follow-ups, JPEG and WebP, a button converted to HTML, a flow diagram, a chart, a Python exception and code transcription. The tests used synthetic fixtures and answer checks specific to those fixtures. They do not establish general OCR accuracy.

[Four coding assistants](clients.md) independently read the same two numbers from an attached screenshot. The Python OpenAI 3.74.1 and Anthropic 2.23.0 SDKs also read a generated square through all three interfaces, with streamed and complete responses. All three reported 224 input positions, matching the Messages count endpoint. All three interfaces passed streamed tool calls and follow-ups containing simulated screenshot results. The adapter executed no commands. Nine invalid requests were rejected with HTTP 400, including remote or local paths, mismatched format, invalid base64, a missing attachment, a ninth image and unsupported tool or history options.

## Context and switching

A 640 by 480 screenshot occupied 206 positions near the beginning of a text prompt. The worker retrieved the expected and actual values, 427 and 472, after 32,760 input positions in 22.89 seconds and after 262,136 positions in 236.97 and 240.59 seconds. These times measure first visible text over loopback with no reused prompt tokens. The worker accepted eight reserved output positions at the limit and rejected nine with HTTP 400.

A different image conversation between the two large requests displaced the active attention history. The model rebuilt the prompt correctly. Cached visual embeddings and cached attention history are separate. The worker can retain embeddings even when a long conversation needs another prefill. In a separate isolated sequence the 32K prompt took 21.76 seconds. Extending it to 262,136 input positions reused 32,640 and took 216.53 seconds. Immediately repeating that larger prompt reused all 262,136 positions and reached first visible text in 208 ms. All answers were correct. A 256K prompt with a short answer gives no measurement of sustained long-context generation.

## Interpreting the timings

The tests use a single trusted local user. They omit network transit to another computer and any editor rendering. Warm chat times measure the first nonblank text or a complete tool call at the local adapter. They include prompt formatting. Image encoding is a narrower measurement from the worker log, including the patch transfer on misses, GPU work, weight transfers and projection handling. It excludes HTTP, base64, CPU image preprocessing, language-model prefill and generation.

For commands, dependencies and input limits see [native vision setup](vision.md). Local logs, reference code, weights and original prompt corpora are excluded from the repository.

## Screenshot speed

[Generated build reports](../tests/vision_screens.py) showed an error code that changed for each new image. Every image was submitted twice. The model read the correct code in all 36 responses. All times in the table are medians. Full request times include the complete three-token answer.

| Input | Images | Visual positions | Worker miss | Embedding hit | Full request | Immediate repeat |
|---|---:|---:|---:|---:|---:|---:|
| 640 × 480 | 3 | 206 | 80.81 ms | 0.006 ms | 2.12 s | 97 ms |
| 1280 × 720 | 3 | 578 | 223.89 ms | 0.011 ms | 2.99 s | 99 ms |
| 1920 × 1080 | 12 | 968 | 487.92 ms | 0.016 ms | 3.69 s | 109 ms |

The first three 1080p images had a 509 ms median, so we measured nine more with different codes. Across all twelve, three missed the 500 ms target. The range was 478–555 ms. The sub-50 ms cache goal applies to processing a cached embedding in the worker. Even an exact repeat also incurs image decoding or patch lookup, HTTP and model work. After eviction pressure, the worker recomputed the first 640 × 480 image in 80.16 ms, then reused it in 0.005 ms. Both answers were correct. The observed projected cache peaked at 132,945,920 bytes during these trials, below its 128 MiB limit.

On GPU 1 with a separate 256 MiB scratch allocation, warm medians for those three resolutions were 77, 215 and 473 ms. The integrated path keeps GPU 1 available for the text model and avoids reserving another scratch allocation. In a separate 1080p experiment, skipping attention rescaling when all scale factors were one gave 459 ms against 473–475 ms for the control. The projections for that image were byte-identical. Prefetching values alone took 489 ms. A version with a faster exponential took 454 ms and changed the projected bytes. These isolated variants are excluded from the validated worker.

## Text performance with vision enabled

| Workload | Standalone text control | Vision enabled | Target |
|---|---:|---:|---:|
| Mixed greedy decode, tokens/s | 60.30 | 60.13 | ≥60 |
| Average logical CPU cores during mixed suites | 15.19 | 15.13 | ≤16 |
| Code, 9,024 uncached positions, tokens/s | 1,259.21 | 1,256.41 | ≥1,250 |
| Tools, 8,229 uncached positions, tokens/s | 1,316.31 | 1,313.36 | ≥1,300 |
| Warm new chat, median ms | 182.47 | 187.34 | <200 |
| Warm follow-up, median ms | 207.15 | 206.28 | <250 |

Two passes through the same 35 mixed requests produced 60.07 and 60.18 generated tokens/s. Across 25,914 timed tokens the pooled rate was 0.29% below the standalone text result. All 70 records matched both stored early176a passes for text, finish reason, counts and usage. Five per pass matched the fixture's older hashes, as in the control. All six quality checks and twelve basic cache cases passed.

The prompt measurements pool two blocks of five code and tool pairs with reuse disabled. Each block excluded an initial extra code request. The control used three blocks. The candidate had already served images, so this test does not compare first launch latency. The slowest timed code and tool prompts reached 1,240 and 1,252 tokens/s.

Warm chat results combine four fixed and four varied conversations. Across 40 new chats and 48 follow-ups the 95th percentiles were 290 and 277 ms. The varied subset alone had medians of 222 and 239 ms. The eight resumes had a median of 211 ms. Initial setup for those eight conversations took a median of 7.09 seconds. Meeting the pooled and median goals leaves individual slower requests. These short runs cannot establish statistical equivalence.

### Matched decode

The [matched test](../tests/vision_bench.py) alternated text and image prompts in two ABBA blocks with prompt caching disabled. Both inputs used 1,024 positions and produced the same 512-token continuation in each trial. Excluding the first token from each timed output gave 110.04 tokens/s for text and 110.70 for images, a 0.61% difference. The continuation counts integers in order, which is unusually predictable. Use the mixed suite for typical decode speed.

## Placement and memory

The two cards had only 329 and 499 MiB of free memory at their sampled minima during the mixed suites. Keeping a second permanent copy of the 926 MiB tower on either GPU would displace other allocations. The selected path uses a file-backed host mapping and streams each layer to GPU 0, borrowing 256 MiB from the existing prefill workspace. There is no dedicated persistent device allocation for vision. Device free memory changed from 337/503 MiB before first use to 329/499 MiB after warmup. Other allocations also occur during warmup.

The full mapping was resident at 947,884 KiB. The persistent cache budgets are 64 MiB of decoded patches and 128 MiB of projected rows. Together with the mapping this accounts for about 1.09 GiB, excluding allocator overhead, active requests and the Python processes. The mixed-suite peak service memory was 235.41 GiB versus 234.97 GiB in the earlier control. These peaks include shared page cache effects. A precise incremental private memory measurement remains open. Minimum available host RAM was 14.57 GiB. The service used no swap. The highest sampled SSD temperature during the suites was 66.85 °C. The driver eviction counters advanced by 0.98/0.96 seconds and 0.24/0.23 seconds across the two passes.

## Reproducibility and limits

Two isolated [clean builds](reproducible-build.md) produced identical HIP objects and the exact worker used throughout these tests. Its local SHA-256 was `e9e8b17eacdc0073ebf04de20fb80bb41186eb89106ee887277b149a3a6f17ac`. SDK paths affect the hash.

The worker ran with one OpenBLAS thread. The frontend now sets this automatically for vision. The adapter acquired header-only input counting during the client trials. The final adapter also rejects forced tool selection and adjusts implicit output limits near the context boundary. We reran SDK and workflow tests on that revision. The individual CLI trials and text timings predate those last adapter changes. The 12 offline tests and text-only package checks passed. The final worker was exercised with vision enabled, including text-only requests. A separate cold load of that binary without the optional weights remains untested.

The results apply to one machine and one model revision. The CLI checks cover attachment transport and transcription. The tested APIs cover a stateless subset with client-side function tools. Authenticated multi-user serving, untested clients and general visual reasoning remain outside this validation.
