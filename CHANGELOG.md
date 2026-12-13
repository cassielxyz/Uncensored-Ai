# Changelog

## 1.0.1 — 2026-12-13
- Completed full 4-persona Elephant Goldfish Model (EGM) audit across inference, streaming SSE, database, auth, tunneling, frontend, and notebook cells.
- Fixed Kaggle T4 inference performance and hang causes: `EventStoppingCriteria` + unconditional thread join before lock release, T4 FP16 dtype (`float16` for `sm < 80`) + single-GPU `cuda:0` fast-path (`>= 11.0 GiB` free), token counting streamer (`_TokenCountingStreamer`), stop-sequence prefix trimming, left-side truncation, `<think>\n` closing-tag preservation, and CUDA OOM cleanup.
- Unified SSE streaming via `_shared_sse_response` with 8s `: keepalive` heartbeats, disconnect cancellation draining inside `inference_semaphore`, guaranteed `finish_reason`, and `stream_options.include_usage`.
- Hardened FastAPI & auth: streaming request size guard (`400`/`413`), brute-force login rate limiting + token revocation, persistent SQLite connection reuse with settings cache, non-blocking background tunnel binary download outside lock, and non-blocking Stop-capable streaming in `notebook_panel.py`.
- Expanded automated test suite from 7 to 19 tests (all passing locally against `MockInferenceBackend`) and targeted Kaggle deployment metadata to `jesowin/uncensored-ai`.

## 1.0.0 — 2026-12-10
- Initial implementation of Cassiel Local AI architecture, SQLite schema, `scrypt` + SHA-256 auth, OpenAI-compatible FastAPI gateway, SSE streaming, monochrome dark dashboard, DeepSeek Harness integration, self-contained Kaggle & Colab notebooks, validation scripts, and automated test suite.
- Documented `huihui-ai/Qwen3-8B-abliterated` gated-repo discovery (`gated: auto`) and automatic fallback to ungated `huihui-ai/Huihui-Qwen3-8B-abliterated-v2` when `HF_TOKEN` is absent.
