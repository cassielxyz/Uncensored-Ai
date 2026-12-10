# Cassiel Local AI — API Documentation

## Base URL

- **Local / Notebook localhost:** `http://127.0.0.1:8000/v1`
- **Kaggle Temporary Tunnel (when explicitly enabled):** `https://<id>.trycloudflare.com/v1`

## Authentication

All protected `/v1/*` endpoints require a Bearer API key minted in the dashboard (`sk-cassiel-<token>`):

```http
Authorization: Bearer sk-cassiel-YOUR-GENERATED-KEY
```

- Missing, malformed, invalid, expired, or revoked keys return **HTTP 401**.
- Keys exceeding per-minute RPM limits, total request limits, or token budgets return **HTTP 429**.
- Administrator credentials (`adm_...`) cannot be used on `/v1/chat/completions` or `/v1/models` (returns **HTTP 401**).

---

## Endpoints

### `GET /health` and `GET /v1/health`
Public liveness and model status check.

```json
{
  "status": "ok",
  "service": "Cassiel Local AI",
  "version": "1.0.0",
  "environment": "kaggle",
  "uptime_seconds": 42.1,
  "model_loaded": true,
  "model_id": "qwen3-8b-abliterated",
  "backend": "transformers-bnb"
}
```

### `GET /v1/models` *(Bearer API Key required)*
Returns active loaded model information in OpenAI model-list schema.

### `POST /v1/chat/completions` *(Bearer API Key required)*
Supports `system`, `user`, `assistant`, and `tool` messages, multi-turn conversations, `temperature`, `top_p`, `top_k`, `max_tokens` / `max_completion_tokens`, `repetition_penalty`, `stop`, `enable_thinking`, and `stream`.

#### Non-Streaming Example
```json
{
  "model": "qwen3-8b-abliterated",
  "messages": [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "Write a Python binary search function."}
  ],
  "temperature": 0.6,
  "max_tokens": 512,
  "stream": false
}
```

#### Streaming SSE (`"stream": true`)
Returns `Content-Type: text/event-stream` with incremental `chat.completion.chunk` events and terminates with `data: [DONE]`.

### `GET /v1/account/usage` *(Bearer API Key required)*
Returns request count, token totals, average latency, and recent usage history for the authenticated API key.

### `GET /v1/account/keys` *(Administrator session required)*
Returns hashed key metadata (never plaintext keys).

---

## Python (Official OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-cassiel-YOUR-GENERATED-KEY",
    base_url="https://YOUR-ACTUAL-API-HOST/v1",
)

response = client.chat.completions.create(
    model="qwen3-8b-abliterated",
    messages=[{"role": "user", "content": "Write a Python file manager."}],
)
print(response.choices[0].message.content)
```

## JavaScript (`fetch` SSE Streaming)

```javascript
const response = await fetch("https://YOUR-ACTUAL-API-HOST/v1/chat/completions", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": "Bearer sk-cassiel-YOUR-GENERATED-KEY",
  },
  body: JSON.stringify({
    model: "qwen3-8b-abliterated",
    stream: true,
    messages: [{ role: "user", content: "Explain async generators." }],
  }),
});

const reader = response.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  console.log(decoder.decode(value));
}
```
