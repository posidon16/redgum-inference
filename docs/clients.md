# Connecting coding assistants

Use the adapter on port 18082. The server model ID is `deepseek-v4.1-flash-1214`. Keep `127.0.0.1` as the hostname in these examples. On another computer, use a local port forward to the inference host first. The example key `local` satisfies client configuration checks. The adapter does not authenticate clients.

The same synthetic screenshot contained two numbers, 427 and 472. The CLI tests supplied neither value in the question. Each program was asked to return the expected and actual values in order, without invoking tools. These tests check image input through the real client. They do not exercise every feature in each client.

| Client | API | Screenshot test | Scope |
|---|---|---|---|
| OpenCode 1.19.6 | Chat Completions | Both numbers correct | Local provider, CLI file attachment, plugins off |
| Codex CLI 0.179.0 | Responses | Both numbers correct | Custom provider, read-only session, hosted search disabled |
| Claude Code 2.1.334 | Messages | Both numbers correct | Custom base URL, bare mode, tools off, structured stdin |
| Aider 0.86.2 | Chat Completions | Both numbers correct | Ask mode, local model metadata and read-only image |
| Cline CLI 3.0.77 | Editor protocol | Unverified | The isolated editor session required account authentication before inference |
| Continue, Cursor, Open WebUI | Depends on client configuration | Untested | Client must support a custom local endpoint and send image parts |

## Generation controls

The defaults are unchanged from v0.4.0. The server uses **temperature 1.0, top_p 1.0 and medium thinking** when the client omits those settings. The sampling defaults match the [DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference). A request can override them without restarting the engine. In particular, temperature zero selects greedy decoding and leaves the thinking mode unchanged.

| API | Effort example | Turn thinking off | Reasoning output |
|---|---|---|---|
| Chat Completions | `"reasoning_effort": "medium"` | `"reasoning_effort": "none"` | `reasoning_content` on the message or streamed delta |
| Responses | `"reasoning": {"effort": "medium"}` | `"reasoning": {"effort": "none"}` | A reasoning item with `reasoning_text` content and matching delta events |
| Messages | `"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}` | `"thinking": {"type": "disabled"}` | A thinking block and thinking deltas |

Redgum also accepts `thinking.type` set to `enabled` for Messages. The local model uses an effort level. Anthropic-specific thinking token budgets do not set a separate limit and local blocks have an empty signature. Include the returned assistant history when sending a tool result. The adapter keeps reasoning separate from visible text and parses tool calls only in the visible output.

The pinned DeepSeek template maps `minimal` and `low` to 50, `medium`, `high` and `xhigh` to 75, and `max` to 100. These are effort levels, not token counts. Chat Completions accepts an integer from 1 through 100 for finer control, subject to client validation. The template options `chat_template_kwargs.enable_thinking`, `thinking` and `thinking_mode` remain available. Set `reasoning_effort` to `none` to turn thinking off. When switching modes, remove conflicting template options from the request.

### Client compatibility in v0.5.0

For Chat Completions, v0.5.0 treats `null` as omitted for `seed`, `top_p`, `n`, `stream_options`, `max_tokens` and `max_completion_tokens`. Set one positive output limit. If a client sends both limit fields with different values, the request fails.

For Messages, `is_error: true` on a tool result marks the failure in the prompt. Results from parallel calls stay together before follow-up text. When two jobs use the same tool, include distinct job names in the arguments and results so the model can tell them apart.

### Choosing the output limit

**Output limits include reasoning.** A low limit can end a request before the first visible word. Allow space for both phases, or disable thinking for short deterministic answers. The adapter and direct worker chat both allow up to 8,192 output tokens when the client omits a limit. The 256K context pool includes input and reserved output. The private raw completions endpoint takes a preformatted prompt, adds no chat template and retains its 128-token default.

For example, a Chat Completions client can ask for medium thinking and leave space for the final answer with this request.

```json
{
  "model": "deepseek-v4.1-flash-1214",
  "messages": [{"role": "user", "content": "Explain the difference between a stack and a queue."}],
  "temperature": 1.0,
  "top_p": 1.0,
  "reasoning_effort": "medium",
  "max_tokens": 2048
}
```

If you get reasoning but no answer or tool call, check `finish_reason`. A value of `length` means generation hit the output limit. Increase `max_tokens` or choose `"reasoning_effort": "none"` for a short response.

### Restoring greedy chat

To restore greedy chat without thinking, set both variables in the environments of the adapter and worker before launching them.

```bash
export REDGUM_TEMPERATURE=0
export REDGUM_REASONING_EFFORT=none
```

For the normal defaults leave those variables unset. The temperature range is zero or 0.000001 through 2. Use `REDGUM_SAMPLED_SPEC=0` on the worker to compare against direct sampling. Greedy DSpark remains available. A request's `temperature`, `top_p` and `seed` apply independently to each conversation.

### OpenCode overrides

With the OpenCode 1.19.6 provider below, a local request capture showed that the base configuration omitted temperature and effort. To choose the mode in the client, merge these keys into the model entry. This syntax is specific to the tested version. [OpenCode's model configuration](https://opencode.ai/docs/models/#variants) varies by version and provider.

```json
{
  "reasoning": true,
  "temperature": true,
  "variants": {
    "fast": {"reasoningEffort": "none"},
    "standard": {"reasoningEffort": "medium"},
    "deep": {"reasoningEffort": "max"}
  }
}
```

For example, select `--variant deep` in OpenCode 1.19.6. Its `--thinking` flag controls display. To override the temperature use the agent's `temperature` setting. We confirmed the outgoing request fields with a local test endpoint. Other harnesses may supply their own defaults.

## OpenCode

Merge this provider with the other providers in your configuration. Select `redgum/deepseek-v4.1-flash-1214`. The input modalities and attachment flag allow the client to send screenshots. This configuration was tested on OpenCode 1.19.6.

```json
{
  "provider": {
    "redgum": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Redgum",
      "options": {
        "baseURL": "http://127.0.0.1:18082/v1",
        "apiKey": "local"
      },
      "models": {
        "deepseek-v4.1-flash-1214": {
          "name": "Redgum Vision",
          "attachment": true,
          "tool_call": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 262144, "output": 8192 }
        }
      }
    }
  }
}
```

## Codex CLI

Use the following in a dedicated Codex configuration. Set the top-level fields before the provider table. The adapter accepts ordinary function tools and grouped function tools. Hosted web search is unavailable. Depending on the client version, an unfamiliar model name may produce a fallback metadata warning. The server enforces the context budget.

```toml
model_provider = "redgum"
model = "deepseek-v4.1-flash-1214"
web_search = "disabled"

[model_providers.redgum]
name = "Redgum"
base_url = "http://127.0.0.1:18082/v1"
wire_api = "responses"
```

```bash
codex exec --sandbox read-only -i screen.png -- "Read the two numbers in this screenshot."
```

## Claude Code

Configure the Messages base URL without a trailing `/v1`. Scope the local key and endpoint to the command. The model name can trigger a client warning. This test used a user message with Anthropic base64 image and text blocks as a single JSON line.

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18082 ANTHROPIC_API_KEY=local \
  claude --bare --model deepseek-v4.1-flash-1214 --tools "" -p \
  --input-format stream-json --output-format stream-json --verbose < user-message.jsonl
```

## Aider

Set vision metadata for the custom model. The test used this entry in a local model metadata file called `aider-metadata.json`.

```json
{
  "openai/deepseek-v4.1-flash-1214": {
    "litellm_provider": "openai",
    "mode": "chat",
    "max_input_tokens": 262144,
    "max_output_tokens": 8192,
    "supports_vision": true,
    "input_cost_per_token": 0,
    "output_cost_per_token": 0
  }
}
```

```bash
OPENAI_API_BASE=http://127.0.0.1:18082/v1 OPENAI_API_KEY=local \
  aider --model openai/deepseek-v4.1-flash-1214 --chat-mode ask \
  --model-metadata-file aider-metadata.json --read screen.png \
  --message "Read the two numbers in this screenshot."
```

## Other clients

For compatible clients, select OpenAI-compatible Chat Completions or Responses with base URL `http://127.0.0.1:18082/v1`, or Anthropic Messages with base URL `http://127.0.0.1:18082`. Enable image attachments in the client and send inline image bytes. Sending a filename in a text message does not transmit its pixels. Cloud-hosted clients may be unable to access local endpoints. See [formats and limits](vision.md#sending-images).
