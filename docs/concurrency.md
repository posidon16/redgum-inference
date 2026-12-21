# Concurrent inference experiments

This is development work on top of v0.2.0 (`3314648`). The four-client target is **60 generated tokens/s for each client**, all four decoding concurrently. Returning a fourth HTTP response eventually is insufficient. The lab runs on a 48-core EPYC 7642 with DDR4-2400 and two 32 GiB Radeon AI PRO R9700 cards. No checkpoint conversion, expert pruning or lossy cache changes are included.

## Reproducing the comparison

Use one loopback worker at a time, with the native profile, 28 host workers and 2,384 permanent GPU expert slots. Keep the same user, machine, cooling and power settings. Turn on the experimental scheduler with `REDGUM_CONCURRENT=1`. Leave that variable unset for the original protocol. Set `REDGUM_BATCH_CLIENTS=4` and `REDGUM_BATCH_ROWS=6` for combined speculative batches. A row budget of zero uses only already-issued target tokens when more than one client shares the verifier. Single-client greedy requests retain the usual DSpark path. Sampling retains the single-row target path and a per-request random generator.

For a local benchmark only, set `REDGUM_PROFILE_TIME=1` before starting the concurrent worker to expose monotonic timestamps of verified output groups. Leave it unset on a public-facing endpoint. Run the following with the worker listening on loopback.

```sh
python3 -B -m unittest discover -s tests
python3 -B tests/bench_concurrent.py tests/concurrent_cases.json results.jsonl --check-reference
python3 -B tests/check_isolation.py
python3 -B tests/bench_sessions.py warm.jsonl
python3 -B tests/bench_budget.py "$REDGUM_TOKENIZER" budget.json --width 4 --extent 65536
```

The four synthetic prompts are TypeScript, fiction, PostgreSQL and a science explanation. All use greedy generation, 512 new tokens and disabled prompt caching. For the v0.2.0 run, disable the scheduler and profiling. Each run writes a new file. The reference check validates answer bytes, completion length and stop reason. The chat test needs the companion adapter on port 18082. It changes conversation branches and asks each client to recall its own project word. The budget test reserves the exact extent including generation capacity and checks a distinct answer per request.

## Timing

- `joint_decode` counts verified output tokens **after** the last first token and through the first client finish. Every client uses that same elapsed interval. With one-token target rows a batch contributes one token per active client. Multi-token draft groups are timestamped at delivery to the scheduler. The quantity is absent for disjoint intervals or workers without timing instrumentation.
- `group_decode` divides all output tokens after each client's first by the wall time between the first visible text in the group and the final response. This includes any intervening prompts, queue gaps and tails. It can be reported for a serial worker too.
- `output_per_s` includes all prompts and waiting from the earliest request to the last response. `users` tracks the individual visible stream from first text through completion. Do not sum rates from different intervals.
- `ttft` measures request start to the first visible text. The warm chat test excludes whitespace. Check cache hits and the response content alongside timings. A cached replay, an appended turn and a cold prompt exercise different paths.

## Design notes

One coordinator owns the child process. HTTP threads enqueue and consume bounded per-request streams. Four slots hold independent token histories, sampled generators, speculative state, image references, local attention rings, half-pair compressor state, draft caches and prefix marks. Compressed histories use disjoint, 128-position-aligned ranges. Admission reserves the prompt plus the complete output allowance. A request can wait when a contiguous range is unavailable. Inactive prefix hints affect placement only. The worker confirms an exact match and image identity and invalidates overlapping idle state before it writes.

The verifier packs up to six rows. Each client supplies one anchor, then optional draft tokens. Engram addresses come from each row's own causal history. Embedding, dense projection, routing, shared experts and output projection can run across the batch. Window and compressed KV addresses are relative to each segment. Rollback saves and acceptance decisions are independent. Only committed rows update the placement policy or become visible to the next draft. A single request can resume using the same attention state after another client finishes.

The scheduling choices draw on [vLLM's decode priority and chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/), [Sarathi-Serve](https://arxiv.org/abs/2403.02310), [SGLang's prefix reuse](https://arxiv.org/abs/2312.07104) and [llama.cpp's slots](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md). The EPYC host executes routed experts on the critical path here. The public designs do not establish attainable rates for this machine. Redgum keeps prompt chunks and tentative draft rows in separate transactions.
