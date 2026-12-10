# Google Colab Setup Guide

## Overview

`notebooks/Cassiel_Local_AI_Colab.ipynb` mirrors the full Cassiel Local AI architecture for Google Colab GPU runtimes (`T4`, `L4`, `A100`).

## Steps

1. Upload `notebooks/Cassiel_Local_AI_Colab.ipynb` to Google Colab (`https://colab.research.google.com`).
2. Select **Runtime → Change runtime type → T4 GPU** (or L4/A100 on Colab Pro).
3. *(Optional)* In Cell 02, set `USE_GOOGLE_DRIVE_CACHE = True` to cache Hugging Face weights in `MyDrive/cassiel_hf_cache`. **Never store API keys, SQLite databases containing admin hashes, or credentials in Google Drive.**
4. Execute cells sequentially from top to bottom.

## Policy & Runtime Limitations

- Google Colab's free tier prohibits persistent public web-service hosting, remote proxies, and circumventing anti-abuse controls.
- Therefore, `Cassiel_Local_AI_Colab.ipynb` defaults to **interactive notebook inference and localhost API testing** (`http://127.0.0.1:8000`) with external tunneling disabled (`ENABLE_PUBLIC_TUNNEL = False`).
- Only enable external access on explicitly permitted paid plans or dedicated self-hosted VMs.
