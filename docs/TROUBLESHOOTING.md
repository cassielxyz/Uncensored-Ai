# Troubleshooting Guide

## 1. Gated Model Access Error (`401 / 403`) on `huihui-ai/Qwen3-8B-abliterated`
- **Cause:** `huihui-ai/Qwen3-8B-abliterated` is marked `gated: auto` on Hugging Face.
- **Built-in Handling:** If `HF_TOKEN` is unset, Cassiel automatically logs the gated status and falls back to the ungated, Apache-2.0 successor `huihui-ai/Huihui-Qwen3-8B-abliterated-v2` (from the same author, with 0-layer garbled-code fix and `enable_thinking` support).
- **To force the original repo:** Set `HF_TOKEN` in Kaggle/Colab Secrets after accepting repository terms on Hugging Face.

## 2. Kaggle Disk Space Full (`/kaggle/working` 20 GB limit)
- **Cause:** Caching 16.4 GB model weights inside `/kaggle/working`.
- **Fix:** Ensure `HF_HOME=/tmp/cassiel_hf_cache` is active (configured automatically in Cell 02 of `Cassiel_Local_AI_Kaggle.ipynb`).

## 3. Out-of-Memory (OOM) on Single GPU
- **Fix:** Ensure `load_in_4bit=True` NF4 quantization is active (default when CUDA is available) and lower `context_limit` or `max_new_tokens` in Dashboard → Settings.

## 4. `401 Unauthorized` in DeepSeek Harness / OpenAI SDK
- Check that your Base URL ends with `/v1` (`https://YOUR-HOST/v1`).
- Paste the raw `sk-cassiel-...` token without adding `Bearer ` in UI fields that prepend it automatically.
- Verify the key has not been revoked or expired in Dashboard → API Keys.
