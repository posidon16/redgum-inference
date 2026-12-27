# Concurrent inference in Redgum

One loaded model can handle up to four independent replies. [Enable concurrency](hardware.md#concurrency) on the worker. Serial generation remains the default. Each client has its own attention history, sampling state and prefix cache. Requests reserve space for the prompt and the maximum output in the same 256K pool, so a large request can make others wait.

## v0.5.0 results

Each cell shows **combined generated tokens/s, v0.4.0 → v0.5.0**, on the same two R9700s. For one client we pooled four individual tasks. For two, three and four clients we measured the interval from the last client's first token to the first client's last token. This measures how quickly the clients generate together. The [complete-answer test](benchmarks-v0.5.0.md#streaming-with-four-clients) includes prompt processing and the wait for the last client to finish.

| Thinking | Temperature | 1 client | 2 clients | 3 clients | 4 clients |
|---|---:|---:|---:|---:|---:|
| Off | 0.0 | 57.99 → 58.43 | 66.45 → 66.71 | 61.37 → 61.73 | 72.64 → 72.91 |
| Off | 0.2 | 58.25 → 58.48 | 64.66 → 65.07 | 60.42 → 60.80 | 71.86 → 72.24 |
| Off | 0.5 | 58.42 → 58.52 | 64.51 → 64.60 | 61.71 → 61.95 | 72.79 → 73.25 |
| Off | 0.7 | 58.48 → 58.77 | 64.15 → 64.49 | 61.10 → 61.35 | 71.96 → 72.37 |
| Off | 1.0 | 58.03 → 58.23 | 61.77 → 61.82 | 59.49 → 59.84 | 70.71 → 71.79 |
| Medium | 0.0 | 58.34 → 58.45 | 66.13 → 66.63 | 61.74 → 61.94 | 73.43 → 73.82 |
| Medium | 0.2 | 62.35 → 62.66 | 65.51 → 65.94 | 63.56 → 64.02 | 74.11 → 74.76 |
| Medium | 0.5 | 60.12 → 60.59 | 64.83 → 65.18 | 62.04 → 62.01 | 73.42 → 73.32 |
| Medium | 0.7 | 61.60 → 61.78 | 63.34 → 63.33 | 61.93 → 61.92 | 74.11 → 73.98 |
| Medium | 1.0 | 60.02 → 60.36 | 64.33 → 64.22 | 64.26 → 64.45 | 75.71 → 76.01 |

We used the [original four tasks and seed schedule](#test-method), a 512-token limit, top-p 1.0 and the adaptive scheduler. We ran the release and candidate in both orders with fresh processes. All grouped replies matched their isolated references. At temperature 1.0 and medium thinking, the original seeds used the full 512 tokens for reasoning. Per-client averages for that row appear in the [README](../README.md#concurrent-generation).

The scheduler now uses the history length confirmed by the worker when reserving space for a short branch. See [the coding conversation test](benchmarks-v0.5.0.md#returning-to-a-coding-conversation) for cases where this helps, and [streaming pauses](benchmarks-v0.5.0.md#streaming-with-four-clients) for the measured trade-offs.

## v0.4.0 results

We ran the native profile on an EPYC 7642 with 28 CPU workers, 2,384 permanent GPU expert slots and two 32 GiB R9700s. Each cell shows **combined generated tokens/s (mean per client)**. We measure only the interval when every client is generating, from the last client’s first token to the first client’s last token. Rates include reasoning.

### Thinking off

| Temperature | 1 client | 2 clients | 3 clients | 4 clients |
|---:|---:|---:|---:|---:|
| 0.0 | 58.11 (58.11) | 66.39 (33.19) | 61.77 (20.59) | 73.13 (18.28) |
| 0.2 | 58.55 (58.55) | 65.23 (32.61) | 60.98 (20.33) | 72.24 (18.06) |
| 0.5 | 58.82 (58.82) | 64.67 (32.33) | 62.24 (20.75) | 73.29 (18.32) |
| 0.7 | 58.82 (58.82) | 64.47 (32.23) | 61.48 (20.49) | 72.64 (18.16) |
| 1.0 | 58.42 (58.42) | 62.14 (31.07) | 60.03 (20.01) | 71.59 (17.90) |

### Medium thinking

| Temperature | 1 client | 2 clients | 3 clients | 4 clients |
|---:|---:|---:|---:|---:|
| 0.0 | 59.04 (59.04) | 66.66 (33.33) | 62.09 (20.70) | 73.85 (18.46) |
| 0.2 | 62.76 (62.76) | 65.96 (32.98) | 63.95 (21.32) | 74.54 (18.64) |
| 0.5 | 60.82 (60.82) | 65.23 (32.61) | 62.33 (20.78) | 73.50 (18.37) |
| 0.7 | 62.00 (62.00) | 63.48 (31.74) | 62.53 (20.84) | 74.59 (18.65) |
| 1.0 | 60.58 (60.58) | 64.94 (32.47) | 64.30 (21.43) | 76.22 (19.05) |

One client means all four tasks ran separately. Two clients ran TypeScript and fiction together. The third added SQL and the fourth added a science explanation. The workload changes with client count, which is one reason aggregate speed can fall when adding a client.

At temperature 1.0 with medium thinking, all of these 512-token requests ran out of space during reasoning. Their median waits for the first streamed text were 1.35, 2.05, 2.54 and 3.25 seconds at one through four clients. Four active users each received 19.02–19.08 tokens/s. The service used 27.62 logical cores on average during those four-client runs.

### Complete answers

A second test allowed 2,048 tokens per request at temperature 1.0 with medium thinking. It used the [three short prompts](../tests/bench_answers.py) plus this fourth prompt.

> Write a single PostgreSQL query to list the top three products per category by revenue from sales(category, product_id, amount). Resolve ties by product_id. SQL only.

| Clients | Combined tokens/s | Mean per client | Median first streamed text | Median first visible answer | Answers returned |
|---:|---:|---:|---:|---:|---:|
| 1 | 69.22 | 69.22 | 1.10 s | 6.79 s | 8/8 |
| 4 | 69.41 | 17.35 | 2.36 s | 21.35 s | 8/8 |

The one-client results here use one seed per task and two runs. The [three-seed study](sampled-reasoning.md#single-user-results) measures the same four tasks separately. Clients that hide reasoning will see a longer delay before any text appears.

### Test method

We compared the initial v0.4.0 implementation `dd270b2` with `471f9a1`, then ran the comparison in reverse order. The optimized build was faster at all 40 combinations and on both complete-answer checks in both orders. Each build returned 276 replies in total. We checked reasoning and answer hashes, lengths and stop reasons against the other build and against isolated replies at the same settings. All matched. With four users and thinking off, median first text was 22 ms slower at temperature 0.2 and 18 ms slower at 0.5. Both differences changed sign between runs.

To use these settings on a local benchmark worker, start it with the regular model and tokenizer environment and the following options. Leave timing instrumentation off when serving clients.

```sh
REDGUM_CONCURRENT=1 REDGUM_ADAPTIVE=1 REDGUM_PROFILE_TIME=1 scripts/serve.sh worker
```

1. Use the first four [input messages](../tests/concurrent_cases.json) in file order. Set `stream=true`, request usage, disable prompt reuse with `cache_prompt=false` and use top-p 1.0. Use `reasoning_effort="none"` with `chat_template_kwargs.enable_thinking=false` for the first table. For the second, use `reasoning_effort="medium"` and change the fixture’s explicit `enable_thinking` to `true`.
2. For each temperature and effort, use 512 output tokens and seeds 17531 through 17534 by task. Run all four individually, then submit the first two, first three and all four together. Use a barrier to start each group. For the complete answers use seeds 8500 through 8503 and run the tasks separately and in a group of four.
3. Record reasoning and visible text separately. Use the worker’s `local_token_groups` timestamps and the [common interval calculation](../tests/bench_concurrent.py) to count tokens per group. Sum the token counts and divide by the sum of the intervals across runs. The greedy runner below uses only the first task for its one-client result.

### How requests share the worker

With two active requests, [DSpark](../src/spark.hpp) can propose tokens for both in a single pass. [The verifier](../src/sequences.hpp) reserves an input row for each client and can use up to four more rows for guesses. It checks and commits each history independently. With three or four clients the default scheduler batches one known input row per request. Set `REDGUM_PAIRED_DRAFT=0` to disable the paired path. An explicit nonzero `REDGUM_BATCH_ROWS` also selects the earlier scheduling policy.

## Earlier v0.3.0 results

The rest of this page records the original concurrency experiments and the [single-user comparison with v0.2.0](#single-user-release-check). The launch settings and scheduling policies in these historical tests describe the indicated revisions.

The host has a 48-core EPYC 7642 with DDR4-2400 and two 32 GiB Radeon AI PRO R9700 cards. The model keeps its native weight precision and full expert routing. The key hardware constraints are GPU memory capacity and the bandwidth available to read experts that reside in host RAM. The figures below are measurements for this machine and workload. They do not establish a hard maximum.

| Active clients | Generated tokens/s per client | Combined tokens/s |
|---|---:|---:|
| 1 | 60.64 | 60.64 |
| 2 | 27.35 | 54.69 |
| 3 | 20.31–20.35 | 61.01 |
| 4 | 17.02–17.05 | 68.10 |

These are results from `7b684f1` with the optional adaptive scheduler enabled. The one-client number uses the full 35-request mixed suite. The single TypeScript prompt used to start the concurrency sweep measured 55.94 tokens/s. The multi-client rows use distinct 512-token greedy responses over the common decode interval. Four 64K contexts reached 16.00–16.03 each. With four sampled responses we measured 14.73 each. A long incoming prompt can interrupt generation. Active clients share a changing amount of work, so a fixed per-client speed is not guaranteed.

## Reproducing the comparison

Use one loopback worker at a time, with the native profile, 28 host workers and 2,384 permanent GPU expert slots. Keep the same user, machine, cooling and power settings. Turn on the experimental scheduler with `REDGUM_CONCURRENT=1`. Leave that variable unset for the original protocol. The scheduler defaults to four clients and target-only batches when multiple clients are active. Set `REDGUM_BATCH_ROWS=6` for combined speculative batches or `REDGUM_BATCH_CLIENTS=1` for interleaving. A row budget of zero uses only already-issued target tokens when more than one client shares the verifier. Single-client greedy requests retain the usual DSpark path. Sampled clients always draw from the full target distribution using private random generators. In a mixed batch the verifier returns full scores, takes one known input row for each sampled client and allows drafts only for greedy clients.

For a local benchmark only, set `REDGUM_PROFILE_TIME=1` before starting the concurrent worker to expose monotonic timestamps of verified output groups. Leave it unset on a public-facing endpoint. Run the following with the worker listening on loopback.

```sh
python3 -B -m unittest discover -s tests
python3 -B tests/bench_concurrent.py tests/concurrent_cases.json results.jsonl --check-reference
python3 -B tests/bench_continuous.py tests/concurrent_cases.json rolling.jsonl --cycles 3
python3 -B tests/bench_sampling.py sampled.jsonl
python3 -B tests/check_isolation.py
python3 -B tests/check_prefill_cancel.py
python3 -B tests/check_prefix_release.py
python3 -B tests/bench_sessions.py warm.jsonl
python3 -B tests/vision_concurrent.py
python3 -B tests/bench_budget.py "$REDGUM_TOKENIZER" budget.json --width 4 --extent 65536
python3 -B tests/bench_budget.py "$REDGUM_TOKENIZER" long.json --extent 65536 --reserve 512 --sustain
```

The four synthetic prompts are TypeScript, fiction, PostgreSQL and a science explanation. All use greedy generation, 512 new tokens and disabled prompt caching. For the v0.2.0 run, disable the scheduler and profiling. Each run writes a new file. The reference check validates answer bytes, completion length and stop reason. The chat test needs the companion adapter on port 18082. It changes conversation branches and asks each client to recall its own project word. The budget test reserves the exact extent including generation capacity and checks a distinct answer per request.

## Single-user release check

With concurrency enabled, a single client still uses the scheduler. We compared that path with the serial v0.2.0 worker using the native profile with vision, full routing and DSpark. The measurements below cover the adaptive scheduler. The earlier [fixed schedule measurements](#single-user-results-after-concurrent-use) come from a different build. We did not repeat the full eight-case comparison with every configuration.

At `7b684f1` a lone stream can read the first Engram layer of its next 16K prompt slice while the GPUs process the current slice. Before reuse the worker checks the starting position and token IDs. Opening a different request or cancelling discards the pending slice. With 261,888 input tokens and code first, prefill rose from 979 to 1,030 tokens/s for code and from 981 to 1,031 for prose. The full replay below used the original order, with prose first at this size.

| Single-client metric | Published v0.2.0 | Fresh v0.2.0 | Concurrent build `7b684f1` |
|---|---:|---:|---:|
| Mixed decode, tokens/s | 60.30 | 59.78 | 60.64 |
| Code prefill, tokens/s | 1,270.30 | 1,271.05 | 1,269.39 |
| Tool prefill, tokens/s | 1,318.49 | 1,329.28 | 1,317.69 |
| Mixed service CPU, logical cores | 15.33 | 15.30 | 15.34 |
| Warm new chat median | 179.6 ms | — | 176.7 ms |
| Warm follow-up median | 207.2 ms | — | 214.4 ms |

The published column pools two passes. The fresh control and development build each ran one pass. The latter used `REDGUM_CONCURRENT=1 REDGUM_PROFILE_TIME=1 REDGUM_ADAPTIVE=1`. All 35 mixed responses matched v0.2.0 in text, token counts and finish reason. All 11 code and tool responses matched including the untimed warm-up. All six quality checks passed. The 52 records for fixed and varied chat matched the corresponding v0.2.0 results, tool calls and token counts. Of those, 20 new turns and 24 follow-ups are timed in the table. Comparing the same number of turns from v0.2.0 gives 179.6 and 209.2 ms. The follow-up p95 rose from 272.7 to 290.2 ms on that subset. Both development medians meet the original latency targets. The follow-up slowdown still warrants a repeat.

### Replaying the eight cold requests

The included [release reference](../tests/release_cases.json) records v0.2.0 timings and SHA-256 digests of inputs and answers. The [runner](../tests/bench_release.py) reads the source tree at `3314648` using Git, so that commit must be available locally. It reconstructs the same code and prose prompts with the model tokenizer. The revision field identifies the **input tree**. Supply the running worker revision separately. With one worker on loopback port 18081, no other traffic and the tokenizer environment loaded, use a new output directory for each run.

```sh
python3 -B tests/bench_release.py "$REDGUM_TOKENIZER" "$run" --worker "$worker_revision_and_flags"
python3 -B tests/check_release.py "$run"
python3 -B tests/check_release.py "$fresh_control" "$run"
```

The first comparison uses the bundled release results. The second uses a separate rerun of v0.2.0. The checker requires the same eight cases in order, no prefix hits, 256 generated tokens per case, a length stop and identical input and answer hashes. It recomputes rates from elapsed times. Exit 2 indicates invalid data or a correctness mismatch. Exit 1 flags any slower per-case or combined prefill, decode, first visible text or wall time. Exit 0 means all checks passed for that pair. A timing flag calls for investigation. A single pass cannot distinguish a small engine regression from run-to-run variation. Compare the release to itself as a control, alternate run order and match worker warm-up, client traffic and machine conditions before signing off. Never discard an output mismatch as timing noise.

### What the release check found

The original release run, a fresh v0.2.0 run and the development run replayed identical token IDs in the same order with prefix caching disabled. Each case generated 256 tokens. Both reruns matched the original answer bytes and stop reasons on every case. These comparisons are separate from the shorter mixed suite.

| Eight cold cases | Original v0.2.0 | Fresh v0.2.0 | Concurrent build |
|---|---:|---:|---:|
| Pooled prefill, tokens/s | 1,112.67 | 1,106.73 | 1,107.77 |
| Pooled decode, tokens/s | 50.55 | 50.38 | 51.29 |
| Mean first visible text, s | 98.04 | 98.57 | 98.49 |
| Summed client wall time, s | 824.77 | 829.03 | 827.83 |

Compared with the original release run, generation improved by 1.46% but prefill fell by 0.44% and wall time rose by 0.37%. The fresh release itself took 0.52% longer than the original. Against this fresh control the concurrent build had 0.09% faster prefill, 1.82% faster decode and 0.15% less wall time. The first 9K code request on the freshly loaded release worker spent 2.14 s restoring the draft workspace, versus 0.08 s on the already exercised development worker. The full table includes this difference. As a sensitivity check only, the final seven requests took 815.22 s on the fresh release and 816.40 s on the development worker. Neither comparison establishes zero regression.

| Input and task | Fresh v0.2.0 wall, s | Concurrent wall, s | Fresh v0.2.0 decode, tokens/s | Concurrent decode, tokens/s |
|---|---:|---:|---:|---:|
| 9,216 code | 13.81 | 11.42 | 59.21 | 65.38 |
| 9,216 prose | 12.84 | 12.74 | 45.30 | 46.52 |
| 36,864 prose | 34.09 | 33.70 | 50.53 | 50.49 |
| 36,864 code | 33.16 | 32.68 | 56.79 | 57.83 |
| 128,000 code | 107.72 | 108.45 | 63.37 | 62.51 |
| 128,000 prose | 110.54 | 110.99 | 39.88 | 40.07 |
| 261,888 prose | 258.88 | 259.87 | 43.41 | 42.39 |
| 261,888 code | 258.00 | 257.97 | 53.91 | 57.05 |

The logs show repeated setup when the worker yields between prompt chunks. For 128K code, the time from entering the prompt function through workspace reservation totalled 310 ms across eight slices, compared with 31 ms for one call on the fresh release. For 256K prose it totalled 612 ms across sixteen slices versus 23 ms. This interval includes memory checks and other work before saving. The final restore took about 720 ms on both builds. Neither run logged an SSD temperature pause.

One opportunity for improvement is to reuse an unchanged workspace layout across consecutive slices of the same request. Future tests should retain the memory and temperature checks, account for context switches and cancellation, and compare both worker orders with matched warm-up.

## Timing

- `joint_decode` counts verified output tokens **after** the last first token and through the first client finish. Every client uses that same elapsed interval. With one-token target rows a batch contributes one token per active client. Multi-token draft groups are timestamped at delivery to the scheduler. The quantity is absent for disjoint intervals or workers without timing instrumentation.
- `group_decode` divides all output tokens after each client's first by the wall time between the first visible text in the group and the final response. This includes any intervening prompts, queue gaps and tails. It can be reported for a serial worker too.
- `output_per_s` includes all prompts and waiting from the earliest request to the last response. `users` tracks the individual visible stream from first text through completion. Do not sum rates from different intervals.
- `ttft` measures request start to the first visible text. The warm chat test excludes whitespace. Check cache hits and the response content alongside timings. A cached replay, an appended turn and a cold prompt exercise different paths.

## Design notes

One coordinator owns the child process. HTTP threads enqueue and consume bounded per-request streams. Four slots hold independent token histories, sampled generators, speculative state, image references, local attention rings, half-pair compressor state, draft caches and prefix marks. Compressed histories use disjoint, 128-position-aligned ranges. Admission reserves the prompt plus the complete output allowance. A request can wait when a contiguous range is unavailable. Inactive prefix hints affect placement only. The worker confirms an exact match and image identity and invalidates overlapping idle state before it writes.

The verifier packs up to six rows. Each client supplies one anchor, then optional draft tokens. Engram addresses come from each row's own causal history. Embedding, dense projection, routing, shared experts and output projection can run across the batch. Window and compressed KV addresses are relative to each segment. Rollback saves and acceptance decisions are independent. Only committed rows update the placement policy or become visible to the next draft. A single request can resume using the same attention state after another client finishes.

The scheduling choices draw on [vLLM's decode priority and chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/), [Sarathi-Serve](https://arxiv.org/abs/2403.02310), [SGLang's prefix reuse](https://arxiv.org/abs/2312.07104) and [llama.cpp's slots](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md). The EPYC host executes routed experts on the critical path here. The public designs do not establish attainable rates for this machine. Redgum keeps prompt chunks and tentative draft rows in separate transactions.

### Other hybrid engines

[Project Maya's DeepSeek scheduler](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_main.cpp#L2377-L2455) can vary the number of long prompts taking turns, let short reads go first and allocate time to existing decoders between prompt pieces. Its [drafting decision](https://github.com/mw00/project-maya/blob/51748ca0ee993e970e7dd15f06bbac624531e102/src/ds4/ds4_main.cpp#L2952-L2969) also considers whether the proposed rows fit together. A [multi-user field report](https://github.com/mw00/project-maya/issues/437) found better scaling from drafting at two clients than four. The machine, model build and software revisions differ from this test.

[Radiance's scheduler](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43/core/sched/scheduler.cpp#L2100-L2126) can estimate how many decode rounds fit into a fraction of a prompt step based on measured durations. Redgum's optional scheduling experiment instead sets a deadline after an individual prompt slice. [Saber](https://github.com/GGZ14/saber-engine) illustrates how to measure concurrency and first-token latency separately. [DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) uses expert parallelism at cluster scale. None of those published rates are controls for this pair of cards. The comparisons here use Redgum on the same host.

## Measurements on HomeOne, 21 December 2026

The v0.2.0 mixed-decode reference is 60.30 tokens/s from a 35-request suite. The fresh v0.2.0 control measured 59.78 and the first scheduler build measured 60.24. All 35 reply texts, token counts and stop reasons matched the control, plus six additional quality checks. Service CPU time divided by elapsed time averaged 15.30 and 15.14 cores respectively. Cold code and tool prefill on the first scheduler measured 1,243 and 1,280 tokens/s, below the fresh control's 1,271 and 1,329. These runs are separate from the four synthetic prompts.

Each row below uses a 512-token output cap per client. Group, joint and client rates are in tokens/s. The first two builds had no token-group instrumentation. The serial and interleaved rows give the range over two rounds. Packed variants are single screening runs. All checked texts matched. The joint time is the period during which every client had started generating and none had finished.

| Build and configuration | Clients | Group | Joint | Per client in joint interval | Joint seconds |
|---|---:|---:|---:|---:|---:|
| v0.2.0 serial | 4 | 51.65–52.36 | — | — | 0 |
| 7b2795b interleaved | 4 | 44.90–45.29 | — | — | 36.1–36.8 visible |
| 74b9515 separate attention, four anchors | 4 | 56.40 | 59.90 | 14.97–15.00 | 33.94 |
| 74b9515 up to six draft and anchor rows | 4 | 52.10 | 55.72 | 13.20–14.56 | 35.09 |
| 4bbbf05 combined attention, two anchors | 2 | 52.87 | 55.16 | 27.58 | 18.49 |
| 4bbbf05 combined attention, three anchors | 3 | 57.32 | 60.80 | 20.24–20.28 | 25.15 |
| 4bbbf05 combined attention, four anchors | 4 | 58.25 | 62.53 | 15.63 | 32.6 |
| 4bbbf05 combined attention, up to six draft and anchor rows | 4 | 53.68 | 57.56 | 13.56–15.01 | 33.8 |

The initial 4bbbf05 chat test passed 32/32 answers. Median time to first visible text was 123 ms for an identical prompt, 873 ms on follow-up, 596 ms opening a branch and 1,539 ms on return. Three chats grew across a reservation boundary and required fresh prefill, up to 25.75 s. This motivates the aligned growth space and retained branch extents in 6a7d7d0. The mixed greedy and seeded sampling test passed on 4bbbf05 including a sampled disconnect, a greedy disconnect and four new requests.

### Four-client placement and transfer experiments

The fastest of eight placement trials split the four clients into two pairs. While the CPU evaluated one pair's experts, the GPUs started attention for the other pair. The scheduler kept a longer history of expert popularity and waited for more work to accumulate before offloading host assignments to the GPUs. In concurrent mode this policy applies to four target rows. Two and three clients use a combined batch. For a lower CPU cost on four clients, try `REDGUM_BATCH_POLICY="0 4 6 2 0.995 4.15"` on the worker. The fields are the pipeline switch, first and second offload thresholds, offload limit, heat decay and minimum placement gain. These are experimental settings.

| Four clients, 512 tokens each | Joint tokens/s | Slowest client | Mean CPU cores |
|---|---:|---:|---:|
| Combined, original placement | 61.70 | 15.41 | 23.58 |
| Combined, limit to one offload | 61.01 | 15.25 | 24.09 |
| Combined, longer history | 63.38 | 15.84 | 23.54 |
| Paired, thresholds 4 and 6 | 61.00 | 15.24 | 24.17 |
| Paired, thresholds 6 and 9 | 64.25 | 16.05 | 26.73 |
| Same, repeat | 65.19 | 16.30 | 27.10 |
| Paired, 6 and 9, longer history | 68.11 | 17.03 | 26.91 |
| Paired, promotions disabled during batches | 61.95 | 15.47 | 27.98 |

Two more independent runs of the fastest configuration measured 67.98 and 68.14 tokens/s. All 40 replies in these ten runs matched v0.2.0. The joint rate averaged 68.08 tokens/s, about 17.02 per client or **28.4% of the original four-client target**. With intervening prompts included the group rate was about 63.2. End to end it was 61.7. CPU figures use the worker service's CPU time divided by elapsed wall time, including prompts. Increasing the decay from 0.98 to 0.995 cut moves from about 11,550 to 5,800 per four-client run. Permanent hits remained around 64%.

### Context capacity and latency

These cold tests use synthetic build logs, one distinct expected answer per request and a 32-token output allowance. The rate divides all input tokens by elapsed time from the earliest send through the last client's first visible text. Each row is one run. Longer answers and cache hits change these results.

| Client reservations | Pool | Total input tokens | Combined prompt tokens/s | Last first text |
|---|---:|---:|---:|---:|
| 1 × 262,144 | Default | 262,112 | 1,047 | 250.3 s |
| 2 × 131,072 | Default | 262,080 | 1,243 | 210.9 s |
| 4 × 65,536 | Default | 262,016 | 1,306 | 200.6 s |
| 4 × 131,072 | Double | 524,160 | 1,154 | 454.1 s |

All expected words matched. The double pool used 2,320 permanent expert slots and left 722 and 1,094 MiB of device memory free. With the default pool there were 968 and 1,340 MiB free. Four simultaneous 262,144-position reservations would require an additional 2,400 MiB per GPU over the default. Retaining the device safety margin would move about 194 more experts to RAM, about 3.3 GiB. The observed host margin at registration was smaller, so we did not run that configuration.

With the larger pool and aligned room for conversation growth, all 32 chat answers passed. Median first text improved to 115 ms on identical repeats, 535 ms on follow-ups, 434 ms on branches and 1,403 ms on return. An appended turn still depended on how many tokens we had to replay. Long prompts also competed with active decoders. The next revision rotates the initial 16,384-token prompt slices, uses 1,024-token slices alongside decoding and protects the overlapping suffix of short side questions.

### Verification on the combined build

The opt-in build at `3ebe896` ran the 512-token comparison with its default scheduler. A single TypeScript request measured 55.78 tokens/s. The two-client joint rate was 55.25 (27.63 each), three reached 60.77 (20.23–20.27 each), and four reached 67.68 (16.91–16.95 each). All ten answers matched the release. The TypeScript request alone is a different workload from the mixed single-user suite.

A separate test used temperature 0.75, top-p 0.95, four distinct seeds and 256 output tokens per client. Interleaving delivered 27.41 joint tokens/s. Packing full target scores delivered 60.10 joint tokens/s, 15.03 each. Each concurrent reply matched its isolated seeded response, including length and finish reason. A mixed greedy and sampled test also matched through two disconnects and subsequent reuse. The screenshot test returned the expected identifiers for three groups of four requests. Chat Completions, Responses, Messages, tools, streaming and nine malformed requests passed the SDK checks.

All 32 answers in the four-client warm chat test were correct. Median first text was 134 ms on identical repeats, 506 ms for follow-ups, 428 ms opening another branch and 407 ms when resuming. Follow-ups missed the 500 ms target. Cancelling a streaming request during a 262,144-position prefill let the next short request finish in 9.51 s, down from 18.93 s with the previous heartbeat interval. Cancellation is observed between chunks. Nonstreaming requests have no SSE heartbeat.

### Sustained generation at four 64K contexts

Each client sent 65,024 tokens of synthetic build logs followed by a different writing task, then generated the full 512 tokens. The four answers were byte-identical across the two schedules. All rates are combined tokens/s except the slowest stream, which measures one client from its own first text to completion.

| Schedule | First to last TTFT | Prompt | Joint decode | Group decode | Slowest stream | Total wall |
|---|---:|---:|---:|---:|---:|---:|
| Short prompt slices as soon as anyone starts decoding | 127.75–265.59 s | 979 | 62.82 | 12.07 | 3.06 | 297.12 s |
| Finish the bulk of similar long prompts together | 173.98–179.69 s | 1,447 | 63.06 | 53.67 | 13.42 | 212.07 s |

When several long prompts approach the end together, the scheduler leaves 256–383 positions of input for each final slice. This avoids switching the rest of the group to many small prompt launches. The earliest first token arrived 46 seconds later. The last arrived 86 seconds sooner. During 32.37 seconds of simultaneous decoding the clients achieved 15.76–15.79 tokens/s each. The largest gap between verified output groups was still 5.80 seconds. These are single runs on repetitive inputs. The rates do not predict throughput for four independent repositories.

### Single-user results after concurrent use

The release and development numbers below each pool two passes of the same 35 greedy tasks, 25,914 timed output tokens and ten timed cold prompts of each type. Timed output excludes the first token of each reply. Redgum's worker and vision preprocessing were loaded. The mixed suite disables prompt reuse. Separate warm measurements use the original fixed and varied tool schemas with the whole context pool reset before each pair. We checked that the first request of each series had no cache hits.

| Metric | v0.2.0 | Concurrent build `1ad5fa0`, one client |
|---|---:|---:|
| Mixed decode, tokens/s | 60.30 | 60.62 |
| Code prefill, tokens/s | 1,270 | 1,263 |
| Tool prefill, tokens/s | 1,318 | 1,327 |
| Warm new chat median, 40 turns | 180 ms | 176 ms |
| Warm follow-up median, 48 turns | 207 ms | 210 ms |
| Mixed service CPU, logical cores | 15.33 | 15.24 |
| Physical worker reads, both passes | 19.88 GiB | 23.01 GiB |

All 70 mixed answers, token counts and stop reasons matched the original controls. All 22 code and tool answers including the two untimed prompts matched. All six quality checks passed. The individual decode passes were 60.67 and 60.57 tokens/s. Code prefill was about 0.5% below target. Physical reads depend on the page cache. A small difference between two measurements does not establish a speedup.

The first attempt after four long requests showed a repeatable regression to 59.03 and 58.95 tokens/s. Completed requests with prompt caching disabled kept unused ranges reserved, preventing 76 of the 129 temporary expert slots per GPU from being used. Releasing those ranges and retaining only live checkpoints restored all 129 slots. The no-cache test exercises four simultaneous clients switching caching off and on. There were no stale hits in the corrected build.

With four arrivals 200 ms apart, two runs of the same build delivered 67.32 and 67.71 joint tokens/s using 26.96 CPU cores. All eight replies matched. The four 64K sessions again returned identical text and reached 63.71 joint tokens/s. A repeat of the warm four-client test gave 61 ms for an identical prompt, 599 ms for a follow-up, 431 ms opening a branch and 413 ms on return. All 32 answers passed. The single-user latency targets are met on this sample. Simultaneous follow-ups still need improvement.

### A rolling queue of 35 requests

In this test the next waiting request immediately replaces a finished one, up to four at a time. The queue uses the release suite in its original order, including two 31,744-token inputs, 89,089 prompt tokens in total and 12,992 output tokens. The original 35-task fixture is local. The four included synthetic prompts can be cycled with the same harness. They do not reproduce the long-prompt mix.

| Scheduler | Total wall | Output tokens/s including prompts | Four decoding together, tokens/s | Median / p95 TTFT | Worst TTFT | Max stream gap | CPU cores |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial 1K slices | 530.3 s | 24.50 | 64.52 | 1.44 / 29.90 s | 197.44 s | 8.31 s | 12.69 |
| Fixed bursts, 4K slices | 326.9 s | 39.74 | 64.93 | 1.09 / 32.43 s | 71.85 s | 6.13 s | 18.68 |
| Adaptive bursts and priority | 345.4 s | 37.61 | 64.90 | 1.05 / 11.74 s | 96.14 s | 5.59 s | 17.92 |

Each schedule ran once with 35/35 exact matches. Arrival order and the pairing of requests depend on completion times. The p95 is the observation at zero-based index `round((n-1)*0.95)`, the third longest wait here. The four-decoder column pools only intervals between the first and last token groups of four overlapping requests. The end-to-end column includes time waiting behind new prompts. For comparison, a fresh v0.2.0 serial run delivered about 40.7 output tokens/s end to end using the suite runner's wall time. Serving four clients at once improved overlap but did not increase end-to-end throughput on this prompt-heavy mix.

The default for concurrent operation uses slices up to 4,096 tokens during generation and gives active streams up to twelve group turns between pieces of a longer prompt. With no active decoder, the scheduler still permits 16,384 tokens per slice. On this host, processing a 4K prompt as four 1K pieces took about 14 s, compared with about 5 s in one piece. The extra launches and expert transfers consumed more time than they saved. The slowest visible stream across the queue improved from 0.96 to 6.49 tokens/s.

For a latency experiment set `REDGUM_ADAPTIVE=1` with `REDGUM_CONCURRENT=1`. The scheduler budgets 18% of the last slice's elapsed time for decoding, up to one second or 32 group turns, checked between groups. It can also favour a brief new request and let an older, partly read prompt advance ahead of another long one. After four deferrals that older-read preference yields. Equal cold starts retain the same rotation. This reduced p95 in the test but the slowest stream fell to 2.90 tokens/s and the longest wait for first text increased. Keep this option off for the default throughput comparison.

## What limits the four-client rate?

Our original target was 60 tokens/s per client at four clients, or 240 tokens/s combined. The packed target can execute several clients' dense projections together. The selected experts are harder to share. With 74b9515, the mean four-anchor step across 603 samples took 16.99 ms up to routing, 47.46 ms in the expert phase, 0.91 ms for the output head and 0.10 ms for inputs. These are host intervals and include overlapping work. Of 243.60 host assignments left per four anchors after redirection, 243.46 had distinct weights within their layer.

An expert occupies 9,134,080 bytes on each rank, including losslessly packed scales. Each target token selects 40 × 6 experts. The 2,040-token tail of the four-anchor run touched 13,019 distinct experts. The permanent GPU hit rate was 64.77%. A synthetic host replay with 16 threads per rank measured 120.14 GB/s of useful expert work and 125.60 GB/s read-only. Two simultaneous uploads of expert-sized blocks measured about 27.5 GB/s per card. A memory copy test and an inference workload stress different parts of the machine.

For an optimistic estimate, set `REDGUM_COMMITTED_ROUTES` to a **new** private trace filename before worker startup. Use it only with synthetic traffic. Each committed row records its layer, permanent hit count and six expert IDs in native uint16 format. Keep traces local. Select an uninterrupted decode tail with complete token boundaries. Exclude known-input appends, which may be recorded in layer order. For example, for an isolated four-client, 512-token run ending with 2,040 complete target tokens, run

```sh
end=$(stat -c %s "$trace")
python3 tools/route_ceiling.py "$trace" --begin "$((end-2040*640))" --end "$end" \
    --capacity 2560 --widths 4 --bandwidth 120.14 125.6 153.6
```

Replay grants a free initial cache, perfect future knowledge, free bypass and one load per missing expert across each four-token group. It ignores the draft, dense layers, shared experts, writes, routing, transfers and compute. The same trace costs at least 0.697 GB per target token in this model with 2,560 whole expert slots. Sustaining 240 tokens/s would need 167 GB/s, above the 153.6 GB/s nominal for eight DDR4-2400 channels. A hypothetical 3,500 slots reduces that estimate to 114 GB/s but consumes 59.5 GiB for experts alone. The two cards have 64 GiB in total. These estimates apply to the recorded order, storage representation, group size and cache allowance. Different scheduling, compression or model architectures can change the result.

The paired schedule returned a similar result. Its 2,040-token tail used 13,018 distinct experts, hit permanent GPU slots on 64.35% of selections and repeated 12.28% of selections within groups of four. With 2,560 slots, even the best fixed cache chosen after seeing the trace costs 1.3505 GB/token. At the measured 120.14 GB/s that would leave about 89 tokens/s for the whole group before counting any other costs. The ideal cache replacement model costs 0.7001 GB/token and would need 168.02 GB/s at the goal. The arithmetic assumes reads of whole expert weights, no additional host cache hits and the same grouping. It cannot establish the maximum rate of a future architecture.

For this machine, the practical choice is between faster completion of one conversation and fair progress across several. To approach four times the single-client rate, test a configuration with enough additional GPU memory to keep substantially more routed weights resident and enough bandwidth to execute them. Independent replicas on separate hosts are another option when the target is four isolated interactive sessions. Both alternatives require new measurements.
