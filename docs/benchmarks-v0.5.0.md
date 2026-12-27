# Redgum v0.5.0 benchmarks

The largest improvement was the time spent reading long prompts. With 261,888 input tokens and 256 positions left for the answer, Redgum read the writing prompt in **180.57 seconds** on average. The same prompt took **251.03 seconds** on v0.4.0. Once the answer started, generation ran at 42.11 and 41.84 tokens/s respectively.

We tested the [reference machine](../README.md#reference-system) with two R9700s at 210 W per card, 28 CPU workers and 2,384 permanent GPU expert slots. Both versions used the same native checkpoint, expert order and DSpark draft. We ran v0.4.0 (`b15da2d`) followed by v0.5.0 (`c0af81f`), then reversed the order. Each run started a fresh worker. We excluded loading and warm-up. Rates pool token counts over elapsed seconds.

## Long prompts

We ran the [eight release cases](../tests/release_cases.json) with the serial worker, temperature zero, thinking off and no cached tokens. Both tasks use project files as background. One asks for a Python client and the other asks for a magazine article. Each request stopped at the 256-token limit. The [complete replies](#streaming-with-four-clients) use different tasks.

Each rate below reads **v0.4.0 → v0.5.0**. Prompt time ends at the first generated token. Generation rates measure the remaining 255 tokens.

| Input tokens | Task | Prompt tokens/s | Change | Generated tokens/s |
|---:|---|---:|---:|---:|
| 9,216 | Code | 1,305.80 → 1,412.08 | +8.14% | 63.42 → 63.53 |
| 9,216 | Prose | 1,295.08 → 1,398.32 | +7.97% | 51.28 → 51.51 |
| 36,864 | Code | 1,305.46 → 1,391.77 | +6.61% | 65.66 → 65.79 |
| 36,864 | Prose | 1,294.80 → 1,396.34 | +7.84% | 48.08 → 48.24 |
| 128,000 | Code | 1,246.10 → 1,514.47 | +21.54% | 60.13 → 60.25 |
| 128,000 | Prose | 1,244.06 → 1,508.52 | +21.26% | 43.79 → 43.90 |
| 261,888 | Code | 1,047.34 → 1,455.63 | +38.98% | 56.53 → 56.62 |
| 261,888 | Prose | 1,043.25 → 1,450.35 | +39.02% | 41.84 → 42.11 |

All eight input and answer hashes matched the frozen cases in both orders. A separate pair of fresh workers confirmed the gains. Across both 9,216-token prompts the main comparison gained **8.06%** and the repeat gained **7.89%**. At 261,888 tokens the writing prompt gained **39.02%** and **38.80%** respectively. The roughly 39% throughput increase cuts the time spent reading the prompt by about 28%.

The order of earlier requests affects which experts are already on the GPUs. For instance, on the largest writing task, generation went from 44.40 to 44.84 tokens/s in one order and from 39.56 to 39.70 in the other. Small changes in generation speed are hard to distinguish from this variation.

## One user

The [mixed and medium-thinking workloads](sampled-reasoning.md#single-user-results) use the same three seed sets as v0.4.0. The release comparison above and the 35-prompt mixed tests use serial mode. The medium-thinking tests below use one active request on the optional adaptive scheduler. The private mixed fixture has 89,089 input tokens per pass.

| Workload | v0.4.0 generated tokens/s | v0.5.0 generated tokens/s |
|---|---:|---:|
| 35 mixed prompts, greedy | 62.65 | 62.86 |
| 35 mixed prompts, temperature 1.0, thinking off | 61.94 | 62.08 |
| Four tasks, medium thinking, 512-token limit | 58.65 | 58.93 |
| Four shorter tasks, medium thinking, 2,048-token limit | 66.10 | 66.51 |

On the 35 sampled prompts the worker used 365.24 → 362.77 CPU seconds per 1,000 generated tokens, including prompt processing. Mean active logical cores rose from 15.44 to 15.65. Budget about the same CPU capacity as v0.4.0.

## Returning to a coding conversation

The [short branch check](../tests/check_short_branch.py) starts a coding chat with a large shared tool list. It asks an unrelated question using the same tools and immediately returns to the original chat. We time the whole side reply plus the wait for the first nonblank answer on return. The clock starts after the initial answer. All three turns must finish correctly.

| Scenario | Paired trials | v0.4.0 median | v0.5.0 median |
|---|---:|---:|---:|
| Adaptive, greedy, thinking off, 128 output positions | 40 | 8.566 s | 0.391 s |
| Adaptive, temperature 1.0, medium, 2,048 positions | 8 | 0.882 s | 0.910 s |
| Adaptive, medium, two other clients active | 4 | 3.755 s | 3.685 s |
| Serial, greedy, thinking off, 128 positions | 6 | 0.655 s | 0.632 s |
| Serial, temperature 1.0, medium, 2,048 positions | 8 | 0.953 s | 0.942 s |

**Why the first row is different.** The main conversation crossed 8,192 positions but the short side request fit below that boundary. In v0.4.0 the smaller reservation cleared useful history. In v0.5.0 the worker kept the main conversation and reused 7,714 tokens on the side request. All 40 returns retained the main history. These were independent resets of four synthetic cases. The size of the gain depends on this particular cache condition.

With the larger allowance, both versions already kept the main conversation. In adaptive mode the side reply alone took 306 → 330 ms. Two of the four prompts accounted for almost all the delay. The whole detour took 28 ms longer at the median. The equivalent serial test showed no such slowdown.

## Streaming with four clients

The [40-case matrix](concurrency.md#v050-results) measures generation while everyone is active. To measure the full wait we also used the [four shorter tasks](concurrency.md#complete-answers), temperature 1.0, top-p 1.0 and medium thinking. We started at seed 8,500, added the task number starting at zero and used offsets of 0, 10,000, 20,000 and 310,000. Each version ran eight groups in total. All 32 replies per version stopped naturally within the limit of 2,048 tokens each.

| Four clients, complete replies | v0.4.0 | v0.5.0 |
|---|---:|---:|
| Combined tokens/s from first submission to last finish | 61.30 | 61.69 |
| Median time to first text, including reasoning | 2.54 s | 2.49 s |
| Median time to first visible answer | 17.25 s | 17.06 s |
| Median time to finish per client | 22.11 s | 21.92 s |

The combined rate counts every generated token, including reasoning. The latency rows measure each client separately. Clients that hide reasoning can appear idle until the visible answer starts.

**Pauses during startup.** In the four-client greedy test with thinking off, the longest pause per stream at the 95th percentile rose from 2.14 to 2.41 seconds. With eight client observations per build this is the maximum. The first stream began about 0.23 seconds earlier on average, then waited as the worker processed other prompts. All four clients had eight tokens after 3.49 → 3.51 seconds on average. The task served first differed between builds.

**Pauses during generation.** Once all clients were generating, 4 of 60 multi-client groups in the capped matrix had a gap longer than 150 ms between output groups on v0.5.0, versus 1 of 60 on v0.4.0. The longest observed gaps were 375 ms and 351 ms respectively. The spikes occurred on different requests. We have not isolated the cause.

## Running the checks

Use a full Git checkout. The [release benchmark](../tests/bench_release.py) reads project files from a fixed older revision to keep the prompt identical across versions. Start a serial worker with the [native profile](../README.md#start-the-server), leave it idle and run the following from the same checkout with the same model paths as the worker. Use a new output directory for every run.

```bash
source build/venv/bin/activate
export REDGUM_TOKENIZER="${REDGUM_TOKENIZER:-${REDGUM_DIR:-$PWD/build/model}/metadata}"
run="build/release-$(git rev-parse --short HEAD)-$(date +%s)"
python3 tests/bench_release.py "$REDGUM_TOKENIZER" "$run" --worker "$(git rev-parse HEAD) serial"
python3 tests/check_release.py "$run"
```

The checker compares a single directory against bundled v0.2.0 results and flags even small slowdowns. To compare fresh runs, supply the old directory first and the new one second. See [the checker and its exit codes](concurrency.md#replaying-the-eight-cold-requests). A single run covers the eight inputs in one order. The published comparison used both orders and separate warm-ups.

For the short branch check, use an idle worker with `REDGUM_CONCURRENT=1` and `REDGUM_ADAPTIVE=1` and a fresh cache. Start the adapter and run `python3 tests/check_short_branch.py`. This checks four cases once. When measuring v0.4.0, use the v0.5.0 script with `--allow-miss`. The script still requires correct replies.

## Other checks

The worker retained all six selected experts and the shared expert in each of 40 layers. The validation covered both GPUs, sampled and greedy output, full context, prefix reuse, cancellation, screenshots and tool calls. The CPU sampler replay agreed on 65,495 token and generator state comparisons. All 2,330 raw output token IDs matched across the three sampled worker configurations. These checks cover the tested inputs and reference machine.

See [client compatibility](clients.md) for the APIs and editor tests, including the Cline authentication limitation.
