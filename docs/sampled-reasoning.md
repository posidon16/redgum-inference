# Sampled generation and thinking in v0.4.0

On the [reference system](../README.md#reference-system), one client at temperature 1.0 with medium thinking went from **32.54 to 50.55 tokens/s** on three short prompts. The comparison counts all generated tokens, including reasoning. Time to the first word of the final answer depends on how long the model spends thinking.

These results are from a development build on 21 December 2026. See [generation controls](clients.md#generation-controls-in-v040) for the defaults and examples for OpenCode, Chat Completions, Responses and Messages.

## Same prompts and seeds on both versions

We ran one code, one prose and one maths prompt at each temperature and effort setting. Both workers used the native R9700 profile, 28 CPU workers, 2,384 permanent GPU expert slots, the adaptive scheduler and a single active request. The control used the v0.3.0 runtime at `7b684f1`. Its worker and server sources match the release at `c181894`. The candidate used the v0.4.0 worker at `2c8d1d0` and server at `f762579`.

| Temperature | v0.3.0 off | v0.4.0 off | v0.3.0 medium | v0.4.0 medium | Change with medium |
|---:|---:|---:|---:|---:|---:|
| 0 | 53.88 | 53.08 | 53.42 | 52.73 | −1.3% |
| 0.2 | 32.16 | 51.44 | 32.60 | 52.44 | +60.9% |
| 0.5 | 31.87 | 48.15 | 32.81 | 51.10 | +55.7% |
| 0.7 | 31.93 | 48.21 | 32.36 | 51.53 | +59.3% |
| 1.0 | 31.69 | 46.07 | 32.54 | 50.55 | +55.4% |

Rates are tokens/s. Percentage changes use unrounded timings. The test rendered the same model template into token IDs for both versions, bypassing differences in adapter defaults. Each reply generated 256 tokens with `top_p=1`, prompt reuse disabled and a fixed seed per prompt. We divide the total tokens after the first token in each response by total worker decode time. All 30 pairs matched in decoded text hash, prompt and output counts and finish reason.

This is a single pass per case. The small greedy slowdown warrants repeat measurements before drawing a conclusion. The 256-token limit can cut off a response during reasoning. At temperature 1.0 with medium thinking the candidate generated 51.79 tokens/s for code, 47.48 for prose and 52.69 for maths.

## Complete answers

We also asked for a Python function, a short paragraph and a maths answer using the default serial worker with **medium thinking**. These are different prompts from the paired test. Each prompt ran once per temperature, without prefix reuse and with room for 2,048 output tokens. All 15 requests stopped naturally and returned visible text. We checked completion and timing only.

| Temperature | Finished | Tokens/s | First stream text (ms) | First answer text (s) | Total time (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 3/3 | 58.96 | 1,261 | 5.57 | 8.04 |
| 0.2 | 3/3 | 56.97 | 1,108 | 5.94 | 8.50 |
| 0.5 | 3/3 | 56.58 | 1,204 | 6.62 | 9.30 |
| 0.7 | 3/3 | 56.27 | 1,110 | 6.21 | 8.85 |
| 1.0 | 3/3 | 59.63 | 1,110 | 10.95 | 13.77 |

Times are medians measured from the HTTP request. First stream text includes reasoning. First answer text requires a visible, non-whitespace character. At 1.0 that took 3.37 seconds for maths, 10.95 for code and 13.95 for prose. A client that hides reasoning can look idle during this interval. With only three examples and different generated lengths, these timings cannot establish a general relationship between temperature and answer latency.

After the benchmark we raised the direct chat allowance for requests without an explicit output limit to match the adapter. The tests here set an explicit limit. Raw completions retain their previous default.

## Historical mixed workload

We ran the local 35-request release suite once at each temperature with **thinking off** and the default serial worker. The original prompt IDs and output limits were unchanged. Each pass had 89,089 input tokens, including two 31,744-token prompts. We disabled prompt reuse and used top-p 1 and seeds 17321 through 17355. Rates use the same pooled decode formula as above. Wall time includes prefill. Average CPU cores are service CPU seconds divided by wall time.

| Temperature | Timed output tokens | Tokens/s | Average logical cores | Wall time (s) |
|---:|---:|---:|---:|---:|
| 0 | 12,957 | 60.36 | 15.13 | 319.3 |
| 0.2 | 12,957 | 55.62 | 14.65 | 335.0 |
| 0.5 | 12,957 | 55.41 | 14.62 | 335.5 |
| 0.7 | 12,957 | 54.86 | 14.69 | 337.7 |
| 1.0 | 12,957 | 54.18 | 14.65 | 340.9 |

All 35 greedy responses matched the v0.3.0 control in decoded text hash, output count and finish reason. The [published v0.3.0 result](concurrency.md) of 60.64 tokens/s used the adaptive scheduler. That gives context for the serial result of 60.36 tokens/s, with a difference of 0.5%. The historical fixture is private. The public three-prompt test above provides a matched comparison for all five temperatures.

## How sampled verification works

A community contributor suggested extending DSpark to sampled requests. In v0.3.0 a positive temperature made a single client run the full model once per token. The new worker lets DSpark guess several tokens and runs the full model on those positions together. It samples each reached row once, in order, using the request's usual temperature, top-p and random generator.

If a draw matches the guess, the next row has the right history. At the first mismatch the worker emits the draw, drops the remaining guesses and continues from the corrected history. When all guesses match it can use the final row for one extra token. A stop token ends the group. Unused rows consume no random draws. Reusing the original sampler keeps the sequence of draws comparable to direct sampling. Floating-point differences between kernels can still change a sampled answer.

Every 16 groups the worker compares estimated verification cost with the cost of ordinary steps for the tokens produced. If drafting looks slower it pauses for 16 opportunities and tries again. The decision is per request. Set `REDGUM_SAMPLED_SPEC=0` to disable sampled verification. The greedy path and [multi-client scheduling](concurrency.md) retain their existing policies. With multiple active sampled clients the scheduler still packs target rows across conversations.

## Other checks

- Four simultaneous clients at temperature 0.75 and top-p 0.95 generated **60.59 tokens/s combined**, 15.15 each during shared decode. All four 256-token outputs matched the isolated seeded replies and the saved v0.3.0 control. Four simultaneous greedy streams generated 68.20 tokens/s combined.
- The SDK tests covered streaming and complete replies, reasoning usage, truncation, separate client settings, screenshots, tool calls and follow-ups. Isolation tests covered disconnects and subsequent reuse.
- Six short correctness checks passed with thinking off. The five [additional coding questions](../tests/native_quality.py) reproduced the [two historical misses](native-precision.md) at temperature zero with thinking off and a 256-token cap. The index answer ran over the limit and the slice answer was 12 instead of 9. All five passed with medium thinking and a 2,048-token limit. Both the mode and the limit changed.

## Reproduce the public tests

Use the v0.4.0 test scripts for both workers. Run one worker at a time on loopback port 18081. For the paired test, start each with `REDGUM_CONCURRENT=1 REDGUM_PROFILE_TIME=1 REDGUM_ADAPTIVE=1`. Point `REDGUM_TOKENIZER` at the pinned metadata directory. Use new output paths for each run.

```bash
# While the v0.3.0 worker is running
python3 tests/bench_temperature.py "$REDGUM_TOKENIZER" base.jsonl

# After switching to the candidate worker
python3 tests/bench_temperature.py "$REDGUM_TOKENIZER" candidate.jsonl --reference base.jsonl

# After restarting the candidate with the default serial settings
python3 tests/bench_answers.py answers.jsonl
```

The [temperature test](../tests/bench_temperature.py) compares hashes without saving the replies. The [complete-answer test](../tests/bench_answers.py) records timing, token counts, finish reasons and visible answer hashes. Run [the SDK checks](../tests/reasoning_clients.py) with the adapter on loopback port 18082 and the default generation settings.
