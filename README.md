# PDC Assignment 2 — Distributed Food-101 Classifier (`FA23-BCS-132`)

Multi-GPU Food-101 fine-tuning (`ResNet-50` on Kaggle `T4 x2`), containerized FastAPI serving (`sardarhamza09/fa23-bcs-132-food101`), and automated Jenkins CI/CD retraining pipeline triggered on new `data/batch_*.csv` pushes.

## Repository Layout
- `config/FA23-BCS-132.json` — Student split & repository configuration
- `split.py` — Deterministic stratified 70/20/10 split generator
- `data/` — Incoming batch CSVs (`image_id,label`)
- `kaggle/train.py` & `kaggle/kernel-metadata.json` — Multi-GPU Kaggle training & retraining script
- `app/main.py` & `app/requirements.txt` — FastAPI inference service (`/accuracy`, `/predict`)
- `Dockerfile` — Container build for model serving on port `8000`
