# Preparing DeepSeek V4.1 Flash 1214

Redgum reads a pair of RAD1 v2 files. This guide builds them from the [original DeepSeek release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522). Start with the small test below. Only the later `all` command requests hundreds of gigabytes.

**Verification status for v0.1.0.** We ran the new converter on the complete DSpark draft and compared every output plane to the deployed draft. We also reproduced the main conversion plan and checked it against the deployed model and all five original batch records. We didn't have space for a second complete main checkpoint, so the new five-batch main conversion still needs an end-to-end run on a fresh disk.

## Before you download

- Read the [hardware and software requirements](hardware.md). Work on the SSD, including the repository's `build/` directory. Use Python 3.12 for the tested Unicode normalization behavior.
- For an online conversion, allow **about 745 GiB free** on a local filesystem. This is a planning allowance, including temporary shards, output, a 20 GiB reserve and room for tools and caches. An otherwise empty 1 TB drive was the target. The main model and draft need about 650 GiB together once prepared.
- The default path downloads about **475.11 GiB** of complete shard data plus metadata. Files you already keep in a separate source directory count toward your own disk use. A full original snapshot and converted files together exceed one 1 TB drive.
- Choose a new, private output directory. Leave the original shards, any working model and the converter build outside it. The tool owns its `downloads/` subdirectory and removes downloaded shards after verification. It leaves files passed through `--source` in place.

## Run a small test

Run these commands from the repository root. If you already installed with `--converter`, skip the installer. You can omit `--vision` for text only.

```bash
export SDK=/opt/rocm
scripts/install.sh --vision --converter
source build/venv/bin/activate
export REDGUM_DIR="$PWD/build/model"
python tools/conversion/convert.py smoke --tools build/conversion --output "$REDGUM_DIR"
```

The CPU-only test fetches five metadata files, ranges for 48 shard headers and five small tensors. It recreates the token map and recipes, checks both complete conversion plans, writes a small RAD file and appends one real normalization weight. It reads both tensors back and compares the bytes. Look for `Passed two-stage conversion and byte comparison`. The temporary RAD file is removed. Cached metadata stays in place.

The planning step creates sparse files with the logical sizes of deferred inputs. On disk these take only header space. The converter blocks reads of their payloads after parsing the headers. Avoid copying temporary directories with tools that expand sparse files.

## Convert the weights

Check free space and the SSD mount before starting. Use the same shell and output directory as the test.

```bash
df -h "$REDGUM_DIR"
python -u tools/conversion/convert.py all --tools build/conversion --output "$REDGUM_DIR"
```

The converter runs on the CPU. Set `OMP_NUM_THREADS` to change the default of eight conversion threads. The installer uses `JOBS` separately for compilation. The commands support these actions.

| Action | Work performed |
|---|---|
| `plan` | Verify metadata, recreate both recipes and check all tensor mappings |
| `smoke` | Plan, then write and verify two small tensors in separate stages |
| `main` | Build the main checkpoint in five batches |
| `draft` | Build the draft using shards 44, 45 and 46 |
| `all` | Build the main checkpoint, then the draft |

### Using existing downloads

For a complete local snapshot, add `--source` and `--offline`. The directory needs the original shard filenames, configuration, index, tokenizer files and chat template. Keep the snapshot on a separate drive if space is tight.

```bash
python -u tools/conversion/convert.py all --tools build/conversion --output "$REDGUM_DIR" \
    --source /path/to/original/snapshot --offline
```

With only some shards available, omit `--offline` to fetch missing inputs. A cached successful plan plus the three draft shards is enough for an offline draft build. Original Hugging Face safetensors are required. GGUF files use a different layout.

### Disk use and recovery

| Main batch | Original shards | Input GiB | Estimated input plus cumulative output GiB |
|---|---|---:|---:|
| 1 | 2, 4, 17, 43, 47, 48 | 205.42 | 593.42 |
| 2 | 3, 5–13 | 69.09 | 527.09 |
| 3 | 14–16, 18–24 | 69.07 | 597.07 |
| 4 | 25–34 | 69.07 | 667.07 |
| 5 | 35–42 | 55.07 | 697.07 |

The first batch includes the 366 GiB BF16 Engram table and the two layers that use it. Later stages append to the same file. The estimates assume downloaded shards from previous stages have been retired. The tool checks free space before each batch. It can stop before a later batch even if the first one fit.

After a network interruption, rerun the same command. Downloads resume from the saved byte count. The converter checks SHA-256 before using a completed shard. A failed digest needs inspection of the named file before retrying. Verified batches have JSON records beside the partial checkpoint. Keep the directory on the same filesystem and preserve its contents. The tool checks the saved inode and plane offsets on resume.

A first write can resume when a compatible journal survives. A crash during an in-place append may leave an unreadable file. If the state checks fail, preserve the failed directory for diagnosis and start in a fresh one. Never point a serving process at a partial file. The converter only publishes the final filename after validation.

## What you get

| Path under `REDGUM_DIR` | Size | Purpose |
|---|---:|---|
| `main.rad` | 689,200,123,608 bytes | Main model with native MXFP4 experts and BF16 Engram |
| `draft.rad` | 8,505,274,368 bytes | Matching three-layer DSpark draft |
| `metadata/tokenizer.json` and `metadata/chat_template.jinja` | Small | Original tokenizer and prompt format |
| `metadata/`, `*.json` and hidden marker | Small | Verified inputs, recipes and resume records |

For screenshots, run the [separate vision extractor](vision.md#prepare-the-optional-weights) with the same virtual environment. This fetches only the required ranges, even after the large text shards have been retired.

```bash
python tools/extract_vision.py build/vision.safetensors
export REDGUM_VISION="$PWD/build/vision.safetensors"
```

For text only, leave `REDGUM_VISION` unset. Run `scripts/serve.sh check`, then follow [Start the server](../README.md#start-the-server). If your files already live elsewhere, set `REDGUM_MODEL`, `REDGUM_DRAFT` and `REDGUM_TOKENIZER` to their absolute paths instead of setting `REDGUM_DIR`.

## How to verify the conversion

[The manifest](../tools/conversion/1214.json) pins the model revision, source digests and header digests. [The builder](../tools/conversion/build.py) checks out [Radiance v2.6.0](https://codeberg.org/StillDeadcode/radiance/commit/63965a4e2c146b131a54d2e28e8e4b3ab8fabc86) and [Hero422's MXFP4 implementation](https://codeberg.org/Hero422/radiance/commit/8e0524c107197997137c91d12e1d15d702a24749). Their licenses and notices stay with the fetched sources. The builder adds the native expert declarations and reference layout, guards deferred inputs, normalizes unused shape fields and works around two Clang 18 build issues. Only the conversion process uses these external tools.

[The planner](../tools/conversion/planner.py) derives the dense conversion rules from the pinned recipe, removes the expert quantization rules and regenerates Engram data using the pinned tokenizer. The exact recipe and mapping hashes must match. The 8,192 setting used to recreate the conversion plan is independent of the worker's [262,144-position context](../src/context_size.h).

[Verification](../tools/conversion/verify.py) checks the expected weight names, shapes, encodings and previous plane offsets at each stage. It compares every new native expert weight and scale to its input, compares the token map in full and samples Engram rows including the join between the two layers. This is a sampled check of Engram. It doesn't validate every dense projection numerically.

The v0.1.0 checks on the reference machine covered all 31,847 main mappings, 63,981 main plane locations and five saved batch boundaries. The newly converted draft matched all 854 mappings and all 1,622 deployed data planes byte for byte. Whole-file digests can differ because the RAD header includes the converter build date and staging directory. Both files passed the worker's actual CPU-side model reader.

To run the Python regression suite with image dependencies installed and metadata from a successful smoke test, use

```bash
REDGUM_TOKENIZER="$REDGUM_DIR/metadata" python -m unittest discover -s tests -p 'test_*.py'
```
