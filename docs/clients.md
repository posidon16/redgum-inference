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
