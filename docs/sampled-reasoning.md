# Sampled generation and thinking in v0.4.0

On the [reference system](../README.md#reference-system), a single user went from **32.54 to 58.97 tokens/s** at temperature 1.0 with medium thinking on three public prompts. The model can spend many tokens reasoning before you see an answer. See [generation controls](clients.md#generation-controls-in-v040) for changing the defaults in your client.

## Same prompts and seeds on both versions

We measured the same code, prose and maths prompts at five temperatures with thinking off and with medium thinking. The [test](../tests/bench_temperature.py) renders the prompt once per setting and sends the same token IDs to both workers. This lets us measure v0.3.0 with thinking enabled even though its chat adapter disabled thinking by default.

| Temperature | v0.3.0 off | v0.4.0 off | v0.3.0 medium | v0.4.0 medium |
|---:|---:|---:|---:|---:|
| 0.0 | 53.88 | 55.36 | 53.42 | 55.41 |
| 0.2 | 32.16 | 56.11 | 32.60 | 58.50 |
| 0.5 | 31.87 | 53.66 | 32.81 | 57.95 |
| 0.7 | 31.93 | 54.08 | 32.36 | 58.48 |
| 1.0 | 31.69 | 52.25 | 32.54 | 58.97 |

Rates are generated tokens/s, including reasoning. Each test used one active request, the adaptive scheduler, top-p 1.0, fixed seeds, a 256-token limit and no prompt reuse. The archived v0.3.0 run used `7b684f1`, whose worker and server match the release at `c181894`. The v0.4.0 column pools two runs of `471f9a1`. All 30 cases matched the archive in decoded text digest, length and finish reason in both runs. The v0.3.0 measurement was taken on an earlier day.

## Single-user results

We tested the [native profile](../profiles/native-r9700.sh) on two R9700s at 210 W per card with 28 CPU workers and 2,384 permanent GPU slots. We disabled prompt reuse. The worker ran all six routed experts and the shared expert. Tests used temperature 1.0 and top-p 1.0 except where marked greedy.

For the rest of this section, the comparison is **between two v0.4.0 builds**. The initial build `dd270b2` already supported sampled verification. We compared it with `471f9a1` on 23 December 2026. We ran each group of prompts three times with different seeds, switching which build went first on each pass. A pass rate is total generated tokens after the first in each reply divided by total decode seconds. Pooled rates combine token counts and elapsed times across passes. We kept all pauses.

| Workload | Original seeds | Add 10,000 | Add 20,000 | Pooled |
|---|---:|---:|---:|---:|
| 35 mixed prompts, thinking off | 53.86 → 61.74 | 53.67 → 61.52 | 53.14 → 61.51 | **53.55 → 61.59** |
| Four medium-thinking requests, 512 tokens each | 51.66 → 60.63 | 49.96 → 58.10 | 50.07 → 58.01 | **50.55 → 58.89** |
| Four complete answers, medium thinking | 60.17 → 69.56 | 55.05 → 64.60 | 56.72 → 65.85 | **57.23 → 66.60** |

The first two rows were our 60 tokens/s test. **Four of the six passes reached 60.** Both slower medium-thinking passes also fell below 60 in reverse order. All 117 replies matched the starting build, including lengths and stop reasons. The last row is a separate test of time to a visible answer.

- **Mixed prompts.** The serial worker processed 89,089 input tokens per pass on a private 35-prompt fixture, starting at seed 17,321. It reached 912 prompt tokens/s, up from 875. In a separate greedy pass, generation rose from 60.37 to 62.69 tokens/s and prompt processing rose from 894 to 928 tokens/s. The older v0.3.0 figure of 60.64 generated tokens/s used the [adaptive scheduler](concurrency.md#single-user-release-check).
- **Medium thinking.** We ran the four [public prompts](../tests/concurrent_cases.json) individually on the adaptive worker starting at seed 17,531. All reached the 512-token cap. Only one of the 12 replies started its visible answer. The other 11 used the entire budget for reasoning.
- **Complete answers.** We used the [shorter code, prose and maths prompts](../tests/bench_answers.py) plus the [SQL task](concurrency.md#complete-answers), starting at seed 8,500 with 2,048 output tokens available per task. All 12 stopped naturally. Median time from the request to the first streamed text fell from 1.17 to 1.05 seconds. The first visible answer text arrived in 4.85 seconds instead of 5.50, and the full reply took 6.41 seconds instead of 7.33. The longest wait for visible text was 19.29 seconds.

Seeds increase by one per task. The medium and complete-answer workloads averaged 78 and 62 input tokens per request respectively. Their prompt rates include setup and do not predict how quickly the engine will handle a long document.

### CPU use and long context

Average active cores count service CPU seconds divided by elapsed time, covering both prompt processing and generation. The optimized build used more cores while a request was active and fewer CPU seconds per 1,000 output tokens.

| Workload | Average active cores | CPU seconds per 1,000 output tokens | Median first streamed text |
|---|---:|---:|---:|
| Mixed | 14.52 → 15.31 | 387 → 365 | 1.00 → 0.91 s |
| Medium, 512 tokens | 18.13 → 19.34 | 413 → 380 | 1.54 → 1.36 s |
| Complete answers | 19.73 → 21.60 | 392 → 370 | 1.17 → 1.05 s |

The [full-context prose test](../tests/bench_release.py) used 261,888 input tokens and generated 256 more at temperature zero. Across two passes, prompt processing went from 1,023.61 to 1,033.34 tokens/s. Generation changed from 41.30 to 41.24 tokens/s (−0.16%). The answer digests agreed. In a separate local check with an exact 512-token prefix already cached, median first text fell from 4.15 to 3.15 ms.

## How sampled verification works

DSpark guesses several tokens and the main model evaluates those positions together. Redgum [samples each reached position](../src/sampled_draft.hpp) in order from the main model using the request’s temperature, top-p and random generator. If a draw matches the guess, the following position has the correct history. At the first mismatch, Redgum emits the draw and drops any later guesses. If all guesses match, the final position can supply one extra token. Unused positions consume no random draws.

For a single request the worker uses [recent scores](../src/draft_shortlist.hpp) and [estimated agreement](../src/draft_guide.hpp) to guide proposals. Every 16 groups it checks whether the estimated cost of verification exceeded the cost of ordinary steps. If so, it pauses drafting for 16 opportunities before retrying. For [two simultaneous requests](concurrency.md#v040-results) DSpark can propose tokens for both in one pass. Each keeps its own history and generator.

With top-p 1, the [vectorized sampler](../src/sample_blocks.hpp) locates the likely interval in the distribution. At lower top-p, the [nucleus sampler](../src/nucleus.hpp) can often limit sorting to a small set of tokens. If either calculation is ambiguous the worker repeats the scalar calculation with the **same random draw**. Set `REDGUM_SAMPLED_SPEC=0` on the worker to disable sampled drafting.

## Correctness checks

- In a CPU replay of 2,042 saved distributions, all 65,495 token and generator-state comparisons agreed with the starting sampler and an independent scalar implementation. We also checked ties, broad distributions and boundary cases with the [full-vocabulary](../tests/test_sample_blocks.py) and [top-p](../tests/test_nucleus.py) tests. Different kernels or hardware can still cause floating-point differences.
- In a separate direct worker test, all 2,330 output token IDs across 31 requests matched with sampled drafting off, on and optimized. The [concurrency tests](concurrency.md#v040-results) also compared each conversation against its isolated output.
- The SDK checks covered streaming and complete replies, reasoning usage, truncation, independent settings, screenshots, tools and follow-ups. Other tests covered cancellation, prefix reuse and request isolation.
- Both builds passed three of the five [coding questions](../tests/native_quality.py) at temperature zero with thinking off and a 256-token cap. One indexing answer hit the limit and a reverse-slice answer was wrong. Both builds passed all five with medium thinking and a 2,048-token limit. The effort and limit changed together.

## Reproduce the public tests

Use the v0.4.0 test scripts for both workers. Run one worker at a time on loopback port 18081. For the temperature test, start each with `REDGUM_CONCURRENT=1 REDGUM_PROFILE_TIME=1 REDGUM_ADAPTIVE=1`. Point `REDGUM_TOKENIZER` at the pinned metadata directory. Use new output paths for each run.

```bash
# While the v0.3.0 worker is running
python3 tests/bench_temperature.py "$REDGUM_TOKENIZER" base.jsonl

# After switching to the v0.4.0 worker
python3 tests/bench_temperature.py "$REDGUM_TOKENIZER" candidate.jsonl --reference base.jsonl

# Optional three-task check with the v0.4.0 serial worker
python3 tests/bench_answers.py answers.jsonl
```

The [temperature test](../tests/bench_temperature.py) compares hashes without saving the replies. The [complete-answer script](../tests/bench_answers.py) runs the three shorter prompts once at each temperature. It records timings, token counts, stop reasons and visible answer hashes. The four-task check above also includes SQL and uses the adaptive scheduler. Run [the SDK checks](../tests/reasoning_clients.py) with the adapter on loopback port 18082 and the default generation settings.
