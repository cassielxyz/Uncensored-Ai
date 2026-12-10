# Kaggle Setup & CLI Execution Guide

## Prerequisites

- Verified Kaggle account with weekly GPU quota (`kaggle quota`).
- Kaggle CLI `2.2.5+` installed and authenticated (`kaggle auth login` or `~/.kaggle/access_token`).
- Never commit or print Kaggle credentials.

## Metadata (`kaggle/kernel-metadata.json`)

- **ID / Slug:** `jesowin/cassiel-local-ai`
- **Title:** `Cassiel Local AI`
- **Code File:** `../notebooks/Cassiel_Local_AI_Kaggle.ipynb`
- **Language / Type:** `python` / `notebook`
- **Privacy:** `"is_private": true`
- **Hardware:** `"enable_gpu": true`, `"machine_shape": "NvidiaTeslaT4"` (T4 × 2, 2 × 16 GB VRAM), `"enable_internet": true`

## Automated CLI Commands

```powershell
# 1. Regenerate & validate notebooks
python scripts/build_notebooks.py
python scripts/prepare_kaggle.py

# 2. Push and run on Kaggle (creates or updates kernel)
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# 3. Monitor execution status
kaggle kernels status jesowin/cassiel-local-ai

# 4. Inspect live or completed logs
kaggle kernels logs jesowin/cassiel-local-ai

# 5. Download generated artifacts
kaggle kernels output jesowin/cassiel-local-ai -p kaggle/results

# 6. Pull executed notebook for synchronization
kaggle kernels pull jesowin/cassiel-local-ai -p kaggle/executed -m
```

## Storage & Session Limitations

- `/kaggle/working/` persistent output is capped at **20 GB**. The notebook sets `HF_HOME=/tmp/cassiel_hf_cache` so the ~16.4 GB model weights stay in scratch storage.
- Batch runs automatically shut down the server at Cell 24 so execution completes cleanly. For interactive usage, open the notebook in Kaggle and set `CASSIEL_KEEP_ALIVE=1` (and optionally `CASSIEL_ALLOW_TUNNEL=1`).
- Kaggle sessions are ephemeral and subject to session runtime caps and weekly GPU quota.
