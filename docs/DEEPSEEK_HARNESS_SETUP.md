# DeepSeek Harness & Client Integration Guide

## DeepSeek Harness Custom Provider Configuration

Open **DeepSeek Harness** → **Settings** → **Models** → **Add custom provider** and configure the verified fields:

| Field | Value |
| :--- | :--- |
| **Provider Display Name** | `Cassiel Local AI` |
| **Provider ID** | `cassiel-local` |
| **API Protocol** | `openai-completions` (`OpenAI Chat Completions`) |
| **Base URL** | `https://YOUR-ACTUAL-API-HOST/v1` |
| **API Key** | `sk-cassiel-YOUR-GENERATED-KEY` *(raw key without `Bearer ` prefix)* |
| **Model ID** | `qwen3-8b-abliterated` |

### Copyable JSON Reference
```json
{
  "id": "cassiel-local",
  "name": "Cassiel Local AI",
  "protocol": "openai-completions",
  "baseUrl": "https://YOUR-ACTUAL-API-HOST/v1",
  "apiKey": "sk-cassiel-YOUR-GENERATED-KEY",
  "models": [
    {
      "id": "qwen3-8b-abliterated",
      "name": "Qwen3 8B Abliterated"
    }
  ]
}
```

## Step-by-Step Setup

1. Launch the Kaggle or Colab notebook in interactive mode (`KEEP_SERVER_RUNNING=True`) and verify `Model loaded` in Overview.
2. Open the **API Keys** tab in the Cassiel Dashboard and generate a new `sk-cassiel-...` key. Copy it immediately.
3. Copy your gateway Base URL (include `/v1` at the end).
4. In DeepSeek Harness, create the `cassiel-local` custom provider using `openai-completions`, paste the Base URL and key, and add model `qwen3-8b-abliterated` (or click **Get available models** which calls `GET /v1/models`).

## Streaming & Model Mapping Notes

- **Streaming:** `/v1/chat/completions` emits incremental SSE chunks (`text/event-stream`) ending with `data: [DONE]`.
- **Model Identifier Mapping:** Both `qwen3-8b-abliterated` and the underlying Hugging Face repository ID (`huihui-ai/Qwen3-8B-abliterated` or `huihui-ai/Huihui-Qwen3-8B-abliterated-v2`) are accepted.
- **Thinking Traces:** When `enable_thinking` is enabled, Qwen3 outputs `<think>...</think>` blocks inline before the final answer.

## Other Compatible Clients

- **OpenCode / Cline / Roo Code / Continue:** Select **OpenAI Compatible**, set Base URL to `https://YOUR-ACTUAL-API-HOST/v1`, paste your `sk-cassiel-...` API key, and set Model ID to `qwen3-8b-abliterated`.
- **Limitation:** Unimplemented OpenAI endpoints (`/v1/embeddings`, `/v1/images`, `/v1/audio`) are intentionally not advertised. Temporary Kaggle notebook URLs change each session.

## Connection Verification

```bash
curl -sS "https://YOUR-ACTUAL-API-HOST/v1/models" \
  -H "Authorization: Bearer sk-cassiel-YOUR-GENERATED-KEY"
```
