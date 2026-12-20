# Native image input

Redgum accepts inline PNG, JPEG and WebP images mixed with text. It runs the original DeepSeek V4.1 Flash 1214 vision encoder and projector on the local GPU. Responses contain text and optional function calls. The client supplies tool results. The server does not execute tools.

See [vision results](vision-results.md) and [tested client configurations](clients.md).

## Prepare the optional weights

Use Python 3.11 or later. First [build the worker](../README.md#build-the-worker) and [prepare a matching RAD text checkpoint, DSpark sidecar, tokenizer and chat template](conversion.md). Keep the build directory and model files on an SSD with enough room for the runtime cache. For vision, install the optional Python packages in both the frontend and adapter environments.

```bash
python3 -m pip install -r requirements-vision.txt
mkdir -p build/cache
python3 tools/extract_vision.py build/vision.safetensors
export REDGUM_VISION="$PWD/build/vision.safetensors"
```

The extractor reads byte ranges from the [pinned official release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522). It downloads only headers and needed ranges from 42 shards. To use existing complete shards, add `--source /path/to/shards`. The input directory must contain full weights. Sparse planning headers are unsuitable. The tool refuses to overwrite files and verifies the complete output digest before publishing it locally.

The resulting safetensors file is 970,629,832 bytes, including its header. It holds 306 tensors in original precision, including BF16 projections and FP32 visual router biases. Both extractor and server expect SHA-256 `738f4fb1c922d8abe4a62c77c1bf82d58791c9ae18b5fbe1dba4f6cfa821cc2b`. No text weights are rewritten. With `REDGUM_VISION` unset, the worker runs without this file or the optional Python packages.

## Start on the reference machine

Run from the repository root. Replace the example paths with absolute paths to the prepared files. The tokenizer directory must contain `tokenizer.json` and `chat_template.jinja`. For image input, keep `REDGUM_VISION` set in the worker shell as shown above. For text only, leave it unset and install `requirements.txt`. Make sure both GPUs are idle and the previous server has released its allocations. See the [hardware constraints](../README.md#reference-system).

```bash
export REDGUM_MODEL=/path/to/main.rad
export REDGUM_DRAFT=/path/to/draft.rad
export REDGUM_TOKENIZER=/path/to/tokenizer-directory
mkdir -p build/cache
python3 tests/check_package.py --formatter
(
  source profiles/dual-r9700.sh
  export TOKENIZERS_PARALLELISM=false
  python3 -u server/serve.py "$REDGUM_MODEL" --folder "$REDGUM_TOKENIZER" \
      --workers 28 --slots 2464 --port 18081
)
```

Once the worker reports `HTTP ready`, open a second terminal in the repository root. Activate the same Python environment, set the same tokenizer directory and start the adapter.

```bash
export REDGUM_TOKENIZER=/path/to/tokenizer-directory
python3 -u server/adapter.py
```

From a third terminal, check the model record.

```bash
curl -fsS http://127.0.0.1:18082/v1/models
```

The model record reports `"multimodal": true` when vision is enabled and `false` for a text-only worker. Use port 18082 for chat, tools and image attachments. Port 18081 is the internal worker frontend. Both bind to loopback. They have no authentication. For clients on another machine use a protected tunnel or authenticated gateway. Keep the adapter Host header set to its numeric loopback address. Browser requests with an Origin header are rejected.

## Sending images

Use model ID `deepseek-v4.1-flash-1214`. The client reads files locally and submits the bytes. Local paths, remote URLs, file IDs, animated images and external image fetches are unsupported. The adapter accepts at most eight images per request, 8 MiB per decoded file, 16,777,216 source pixels per image, 16,384 pixels on either side and a 24 MiB encoded request body. The internal frontend also limits the tokenized JSON request to 32 MiB. Image positions count toward the shared 262,144-token input and output budget.

| Interface | User content | Tool screenshots |
|---|---|---|
| `POST /v1/chat/completions` | `text` and `image_url` parts containing a data URL | Local extension using tool content parts with a matching `tool_call_id` |
| `POST /v1/responses` | `input_text` and `input_image` parts containing a data URL | A `function_call_output` with an output array and matching `call_id` |
| `POST /v1/messages` | `text` and `image` blocks with a base64 source and MIME type | A user `tool_result` block with nested content and matching `tool_use_id` |
| `POST /v1/messages/count_tokens` | Same message format as Messages | Counts expanded image spans |

Example with the OpenAI client and an existing screenshot in the current directory.

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18082/v1", api_key="local")
png = base64.b64encode(Path("screen.png").read_bytes()).decode("ascii")
response = client.responses.create(
    model="deepseek-v4.1-flash-1214",
    store=False,
    input=[{"role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + png},
        {"type": "input_text", "text": "Which test failed and what did it expect?"}
    ]}],
    max_output_tokens=256,
)
print(response.output_text)
```

These are stateless subsets of the [Responses](https://developers.openai.com/api/docs/guides/images-vision), [Messages](https://platform.claude.com/docs/en/build-with-claude/vision) and Chat Completions interfaces. Send the complete conversation, including earlier image parts, on follow-ups. Use function tools with automatic selection or disable tools. Hosted search, background processing, stored response IDs, forced tool selection, hosted reasoning controls and arbitrary vendor extensions are outside the supported subset. Clients can require extra features or explicit model metadata before enabling attachments.

## Implementation

The image planner follows the [official preprocessing convention](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/image_processor.py). It produces normalized BF16 RGB patches of 14 by 14 pixels. The HIP encoder applies 32 bidirectional transformer layers, 2D rotary embeddings, full-image attention, a padded 3 by 3 merge and the learned two-layer projector. Each image consumes up to 1,024 positions including learned start, end and newline embeddings. DeepSeek uses token 129264 throughout the span.

The worker borrows the existing 256 MiB prompt workspace on the first GPU and transfers weights layer by layer. Visual embeddings enter the same full-routing language model as text. The image mask selects a separate routing bias at every layer, suppresses Engram contributions on the span and stops text n-grams crossing the image boundary. The cache includes the processed image digest, patch geometry and positions. Changing the image, its order or location prevents reuse of mismatched attention state. The worker asks for patches only on a miss. The patch cache holds up to 64 MiB per Python process, and the worker caches up to 128 MiB of projected BF16 rows. These are process-local caches for a single trusted user.

## Tests

Run offline checks with `REDGUM_TOKENIZER` set. They check the extraction layout, image limits, token counts, parallel tool ordering, protocol events and namespace handling.

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

For live tests, use an isolated adapter with vision enabled. Install the optional `openai` and `anthropic` client packages for the SDK tests. The workflows require the DejaVu Sans Mono font. These programs use only generated fixtures and local requests.

```bash
python3 tests/vision_workflows.py
python3 tests/vision_clients.py
python3 tests/vision_screens.py
python3 tests/vision_screens.py --extra-hd
```

The screenshot test reports full response seconds. Compare the worker log entries containing `vision count=` and `elapsed_ms=` to separate uncached worker encoding from embedding hits. Run on a fresh cache for alternating misses and hits.

[Matched decode and retrieval](../tests/vision_bench.py) use the private worker frontend on loopback port 18081. Supply whitespace-separated token IDs from non-sensitive ordinary text encoded with the matching tokenizer. Use at least 1,000 IDs for matched decode or 262,144 IDs for the optional long test. The test requires exclusive access to the worker and uses greedy generation. Filler content can change the model's output. The exact local benchmark corpus is excluded from the repository.

```bash
python3 tests/vision_bench.py /path/to/text-token-ids --long
```

For an independent numerical comparison, use a trusted copy of [DeepSeek’s pinned vision.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py). The test imports that Python file. Install CPU PyTorch and safetensors in a test environment. Stop other heavy GPU workloads before running, and select the correct device index. Omit the image option to run on deterministic synthetic patches.

```bash
make build/bin/vision_encoder
python3 tests/check_encoder.py "$REDGUM_VISION" /path/to/trusted/vision.py --gpu 0
python3 tests/check_encoder.py "$REDGUM_VISION" /path/to/trusted/vision.py --gpu 1 --image screen.png
```

The comparison measures BF16 patch projection through all 32 blocks and the aligner. The GPU performs tiled online softmax and rounds intermediate probabilities to BF16. Floating-point reduction order and rounding differ from CPU attention. The test checks relative L2 error below 0.1 and cosine similarity of at least 0.995 across flattened projected features. These thresholds were chosen for local regression testing.
