<div align="center">

<img src="assets/hero-banner.svg" alt="Cassiel Local AI — Uncensored Coding & Reasoning LLM Gateway" width="100%" />

<br /><br />

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cassielxyz/Uncensored-Ai/blob/main/notebooks/Cassiel_Local_AI_Colab.ipynb)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Cassiel_Local_AI-20BEFF?style=flat&logo=kaggle&logoColor=white)](https://github.com/cassielxyz/Uncensored-Ai/blob/main/notebooks/Cassiel_Local_AI_Kaggle.ipynb)
[![Model: Qwen3-8B Abliterated](https://img.shields.io/badge/HuggingFace-Qwen3--8B--abliterated--v2-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/huihui-ai/Huihui-Qwen3-8B-abliterated-v2)
[![FastAPI Gateway](https://img.shields.io/badge/FastAPI-OpenAI_%2Fv1-009688?style=flat&logo=fastapi&logoColor=white)](docs/API_DOCUMENTATION.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-38BDF8?style=flat)](https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE)

**Self-hosted, minimally restricted coding & reasoning AI platform powered by `Qwen3-8B-abliterated` — featuring an OpenAI-compatible API gateway, SHA-256 `sk-cassiel-*` key management, shadcn-inspired dark control plane, inline notebook chatbot, and DeepSeek Harness integration.**

[Quick Start (Kaggle)](#kaggle-gpu-t4--2-quick-start) · [Quick Start (Colab)](#google-colab-quick-start) · [DeepSeek Harness Setup](#deepseek-harness-integration) · [API Docs](docs/API_DOCUMENTATION.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

</div>

---

## <img src="assets/icons/sparkles.svg" width="20" height="20" align="absmiddle" alt="" /> Highlights

<img src="assets/features-cards.svg" alt="Cassiel Local AI Feature Highlights" width="100%" />

| Capability | Details |
| :--- | :--- |
| **Coding & Reasoning LLM** | Targets [`huihui-ai/Qwen3-8B-abliterated`](https://huggingface.co/huihui-ai/Qwen3-8B-abliterated) with automatic documented fallback to ungated [`huihui-ai/Huihui-Qwen3-8B-abliterated-v2`](https://huggingface.co/huihui-ai/Huihui-Qwen3-8B-abliterated-v2) (`40,960` context, `enable_thinking` toggle) |
| **Universal OpenAI `/v1` API** | `GET /v1/models`, `POST /v1/chat/completions` (non-streaming & SSE `text/event-stream` ending with `[DONE]`), `GET /v1/account/usage`, `GET /v1/health` |
| **Inline Notebook Control Plane** | Running the notebook displays a dark **AI Chat** + **API Keys (`sk-cassiel-*`)** + **Gateway & Harness** panel directly inside Kaggle & Colab |
| **Full shadcn Dark Dashboard** | Overview telemetry, multi-session AI Playground with `<think>` reasoning trace & code copy, API Key mint/revoke/delete, Analytics, and Settings |
| **One-Time Model & Wheel Cache** | Reuses `/kaggle/input`, Kaggle **Persistence**, or Google Drive `HF_HOME` + `cassiel_wheels` with `local_files_only=True` so restarts skip re-downloading `16.4 GB` |
| **Security by Default** | `sk-cassiel-*` keys generated via `secrets` and stored **only as SHA-256 hashes**; admin panel protected with `scrypt` + HMAC tokens; per-key RPM & token budgets |

---

## <img src="assets/icons/layers.svg" width="20" height="20" align="absmiddle" alt="" /> Architecture

<img src="assets/architecture.svg" alt="Cassiel Local AI System Architecture" width="100%" />

---

## <img src="assets/icons/link.svg" width="20" height="20" align="absmiddle" alt="" /> Direct Links & Resources

| Resource | Direct Link |
| :--- | :--- |
| **Colab Notebook (1-Click Launch)** | [Open `Cassiel_Local_AI_Colab.ipynb` in Google Colab](https://colab.research.google.com/github/cassielxyz/Uncensored-Ai/blob/main/notebooks/Cassiel_Local_AI_Colab.ipynb) |
| **Kaggle Notebook** | [View `Cassiel_Local_AI_Kaggle.ipynb`](https://github.com/cassielxyz/Uncensored-Ai/blob/main/notebooks/Cassiel_Local_AI_Kaggle.ipynb) |
| **Primary Model (Gated)** | [`huihui-ai/Qwen3-8B-abliterated`](https://huggingface.co/huihui-ai/Qwen3-8B-abliterated) |
| **Recommended Model (Ungated v2)** | [`huihui-ai/Huihui-Qwen3-8B-abliterated-v2`](https://huggingface.co/huihui-ai/Huihui-Qwen3-8B-abliterated-v2) |
| **Hugging Face Read Token** | [`https://huggingface.co/settings/tokens`](https://huggingface.co/settings/tokens) *(optional: removes Hub warning & unlocks gated v1)* |
| **Kaggle API Token Settings** | [`https://www.kaggle.com/settings/api`](https://www.kaggle.com/settings/api) |
| **Documentation Suite** | [API Docs](docs/API_DOCUMENTATION.md) · [DeepSeek Harness](docs/DEEPSEEK_HARNESS_SETUP.md) · [Kaggle Setup](docs/KAGGLE_SETUP.md) · [Colab Setup](docs/COLAB_SETUP.md) · [Security](docs/SECURITY.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) |

---

## <img src="assets/icons/cpu.svg" width="20" height="20" align="absmiddle" alt="" /> Kaggle GPU (`T4 × 2`) Quick Start

> Best option for connecting external desktop apps (**DeepSeek Harness**, **Cline**, **Roo Code**, **OpenCode**) because interactive Kaggle sessions automatically launch a temporary HTTPS **Cloudflare Quick Tunnel** (`HTTP/2` + auto-reconnect watchdog).

1. **Import or Push the Notebook:**
   - Upload [`notebooks/Cassiel_Local_AI_Kaggle.ipynb`](notebooks/Cassiel_Local_AI_Kaggle.ipynb) to Kaggle, **or** run via Kaggle CLI:
     ```powershell
     kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
     ```
2. **Enable Notebook Settings (Right Sidebar on Kaggle):**
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `ON`
   - **Persistence:** `Files only` *(keeps your `16.4 GB` model cache, pip wheels, and `cassiel.db` across restarts)*
   - *(Optional)* **Add-ons → Secrets → Add `HF_TOKEN`** (from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)) to remove Hub rate-limit warnings.
3. **Click `Run All`:**
   - Wait for Section 08 (`Model Loading`, ~2 min on first run; instant local load on cached restarts).
   - At the **very bottom of the notebook (Section 24)**, the **Notebook Control Plane** card displays everything in one place:
     - **DeepSeek Harness Ready-to-Copy Table:** `Provider ID` (`cassiel-local`), `Display name`, `Base URL` (`https://<random-id>.trycloudflare.com/v1`), `API protocol`, **one-time `sk-cassiel-...` session API key**, `Model ID`, recommended `Context window` (`8192`), and recommended `Max output tokens` (`4096`)
     - **Web Dashboard URL** (`https://<random-id>.trycloudflare.com` without `/v1`) & **Admin Password**
     - **Interactive Tabs:** **AI Chat** · **API Keys** · **Gateway & Harness**
4. **If you stop & restart a session later:**
   - Click **Run All** (with Persistence enabled, cached wheels & weights skip re-downloading).
   - If only the tunnel dropped while the session is still alive, re-run **Section 24** (or click **Start Quick Tunnel** in **Gateway & Harness**).

<img src="assets/icons/book.svg" width="16" height="16" align="absmiddle" alt="" /> Full guide: [docs/KAGGLE_SETUP.md](docs/KAGGLE_SETUP.md)

---

## <img src="assets/icons/flask.svg" width="20" height="20" align="absmiddle" alt="" /> Google Colab Quick Start

> Designed for interactive notebook inference, embedded Web Dashboard (`serve_kernel_port_as_iframe`), and automatic one-time Google Drive caching while respecting Colab's free-tier policies.

1. Click the badge: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cassielxyz/Uncensored-Ai/blob/main/notebooks/Cassiel_Local_AI_Colab.ipynb)
2. Select **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. *(Optional)* Add `HF_TOKEN` in Colab's **Secrets** sidebar (<img src="assets/icons/key.svg" width="14" height="14" align="absmiddle" alt="" />).
4. Click **Runtime → Run all**:
   - **One-Time Cache:** Cell 02 mounts Google Drive automatically (`USE_GOOGLE_DRIVE_CACHE = True`) and stores weights (`MyDrive/cassiel_hf_cache`) + wheels (`MyDrive/cassiel_wheels`) when `≥ 17.5 GiB` is free. *(Credentials and `cassiel.db` stay out of Drive for security.)*
   - **Embedded UI:** Section 24 (bottom cell) embeds the full shadcn Web Dashboard directly inside the notebook cell alongside the DeepSeek Harness copy table and inline **AI Chat** / **API Keys** tabs.
   - **Policy Note:** Free Colab prohibits external web-service hosting/proxies (`127.0.0.1` is in-notebook only). Set `COLAB_PAID_PLAN_AUTHORIZED = True` in Cell 02 only if you are on a paid Colab plan permitting external endpoints.

<img src="assets/icons/book.svg" width="16" height="16" align="absmiddle" alt="" /> Full guide: [docs/COLAB_SETUP.md](docs/COLAB_SETUP.md)

---

## <img src="assets/icons/zap.svg" width="20" height="20" align="absmiddle" alt="" /> DeepSeek Harness Integration

<img src="assets/deepseek-flow.svg" alt="DeepSeek Harness 4-Step Integration Flow" width="100%" />

Open **DeepSeek Harness → Settings → Models → Add custom provider** and fill in:

| Field | Value |
| :--- | :--- |
| **Provider ID** | `cassiel-local` |
| **Display name** | `Cassiel Local AI` |
| **Base URL** | `https://YOUR-TRYCLOUDFLARE-ID.trycloudflare.com/v1` *(keep `/v1`, no trailing slash)* |
| **API protocol** | `OpenAI Chat Completions` (`openai-completions`) |
| **API key** | `sk-cassiel-YOUR-GENERATED-KEY` *(raw key without `Bearer ` prefix)* |
| **Model ID** | `qwen3-8b-abliterated` |
| **Context window** | `8192` *(matches Cassiel default `context_limit`; raise both up to `40960` in Settings if desired)* |
| **Max output tokens** | `4096` *(oversized client defaults like `128000` are also safely clamped server-side)* |

### Copyable Provider JSON
```json
{
  "id": "cassiel-local",
  "name": "Cassiel Local AI",
  "protocol": "openai-completions",
  "baseUrl": "https://YOUR-TRYCLOUDFLARE-ID.trycloudflare.com/v1",
  "apiKey": "sk-cassiel-YOUR-GENERATED-KEY",
  "models": [
    {
      "id": "qwen3-8b-abliterated",
      "name": "Qwen3 8B Abliterated"
    }
  ]
}
```

> **Troubleshooting `could not reach http://127.0.0.1:8000/v1/models`:** Desktop apps on your PC cannot reach `127.0.0.1` inside a remote Kaggle/Colab container. Use the `https://....trycloudflare.com/v1` URL from Kaggle Interactive.

<img src="assets/icons/book.svg" width="16" height="16" align="absmiddle" alt="" /> Full client guide (including **OpenCode**, **Cline**, **Roo Code**, **Continue**): [docs/DEEPSEEK_HARNESS_SETUP.md](docs/DEEPSEEK_HARNESS_SETUP.md)

---

## <img src="assets/icons/code.svg" width="20" height="20" align="absmiddle" alt="" /> SDK & API Usage Examples

### Python (`openai` SDK — Streaming)
```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-cassiel-YOUR-GENERATED-KEY",
    base_url="https://YOUR-TRYCLOUDFLARE-ID.trycloudflare.com/v1",
)

stream = client.chat.completions.create(
    model="qwen3-8b-abliterated",
    messages=[
        {"role": "system", "content": "You are a senior systems engineer."},
        {"role": "user", "content": "Write an async Python rate limiter."},
    ],
    temperature=0.6,
    max_tokens=1024,
    stream=True,
)

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### JavaScript (`fetch` SSE Streaming)
```javascript
const response = await fetch("https://YOUR-TRYCLOUDFLARE-ID.trycloudflare.com/v1/chat/completions", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": "Bearer sk-cassiel-YOUR-GENERATED-KEY"
  },
  body: JSON.stringify({
    model: "qwen3-8b-abliterated",
    stream: true,
    messages: [{ role: "user", content: "Explain FastAPI SSE streaming." }]
  })
});

const reader = response.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  console.log(decoder.decode(value));
}
```

### cURL
```bash
curl -N "https://YOUR-TRYCLOUDFLARE-ID.trycloudflare.com/v1/chat/completions" \
  -H "Authorization: Bearer sk-cassiel-YOUR-GENERATED-KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-8b-abliterated","stream":true,"messages":[{"role":"user","content":"Hello Cassiel"}]}'
```

---

## <img src="assets/icons/activity.svg" width="20" height="20" align="absmiddle" alt="" /> Verified Runtime Telemetry (Kaggle `T4 × 2`)

Measured during live Kaggle CLI batch verification (`jesowin/cassiel-local-ai`):

- **Hardware:** `2 × NVIDIA Tesla T4` (`14,911 MB` VRAM each = `29,822 MB` total), CUDA `13.0`, PyTorch `2.11.0+cu130`, `31.35 GB` RAM
- **Model Loaded:** `huihui-ai/Huihui-Qwen3-8B-abliterated-v2` (`4bit-nf4-bfloat16`, `device_map="auto"`, `5,853 MB` allocated, `40,960` max context)
- **Live GPU Checks Passed:** coding generation, `<think>` reasoning generation, multi-turn recall, dashboard assets & admin auth, OpenAI Python SDK completion, raw SSE `[DONE]` streaming, revoked key `401` rejection, SQLite zero-plaintext audit
- **Local Automated Test Suite:** `python -m pytest -v` (`10 passed, 0 warnings` using `MockInferenceBackend`)

---

## <img src="assets/icons/shield.svg" width="20" height="20" align="absmiddle" alt="" /> Security Highlights

- API keys (`sk-cassiel-<token>`) are generated using Python `secrets.token_urlsafe(32)`, displayed **once** at creation, and stored solely as **SHA-256** hashes.
- Administrator sessions use salted **`scrypt`** password hashing (`hashlib.scrypt` + `hmac.compare_digest`) and signed `adm_...` tokens; admin tokens are rejected on `/v1/chat/completions`, and normal API keys are rejected on admin endpoints.
- Supports expiration dates, per-key sliding-window RPM rate limits, total request quotas, token budgets, immediate revocation, and `1 MiB` request-size limits.
- Read full threat model & controls in [docs/SECURITY.md](docs/SECURITY.md).

---

## <img src="assets/icons/folder.svg" width="20" height="20" align="absmiddle" alt="" /> Repository Structure

```text
Cassiel_Local_AI/
├── assets/                     # Custom SVG banners, icons & architecture diagrams
│   └── icons/
├── notebooks/
│   ├── Cassiel_Local_AI_Kaggle.ipynb
│   └── Cassiel_Local_AI_Colab.ipynb
├── src/
│   ├── api/                    # FastAPI OpenAI gateway & frontend asset loader
│   ├── auth/                   # scrypt admin auth, SHA-256 key hashing, rate limiter
│   ├── common/                 # Shared config & Pydantic schemas
│   ├── database/               # Parameterized SQLite persistence & analytics
│   ├── inference/              # Modular Transformers + BitsAndBytes NF4 backend
│   └── runtime/                # Environment detection, HTTP/2 Quick Tunnel, inline panel
├── frontend/                   # Zero-build shadcn-inspired dark web dashboard
├── tests/                      # Pytest suite (auth, DB, API, streaming, cache, panel)
├── scripts/                    # Notebook builder, validator, Kaggle metadata checker
├── docs/                       # API, DeepSeek Harness, Kaggle, Colab, Security guides
└── kaggle/                     # Kaggle CLI kernel-metadata.json
```

---

## <img src="assets/icons/alert.svg" width="20" height="20" align="absmiddle" alt="" /> Limitations

- Kaggle and Colab sessions are ephemeral (subject to session runtime limits and weekly GPU quotas) and are intended for personal development/prototyping rather than permanent 24/7 production hosting.
- Cloudflare Quick Tunnel (`trycloudflare.com`) generates a new temporary HTTPS subdomain whenever restarted.
- Unimplemented OpenAI endpoints (`/v1/embeddings`, `/v1/images`, `/v1/audio`) are not advertised.
