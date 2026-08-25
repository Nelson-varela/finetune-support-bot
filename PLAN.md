# Plan: Customer Support Assistant (fine-tuning) — progress log

Learning project: fine-tuning with Unsloth + QLoRA on a small model (Qwen2.5-3B-Instruct or Llama-3.2-3B-Instruct), as a first-job portfolio piece.

Environment: Windows 11, RTX 3090 GPU (24GB), Python 3.12 in `.venv` (the system's Python 3.14 doesn't have PyTorch CUDA wheels yet).

## Progress

- [x] **1. Set up the environment** (done — Unsloth imports and detects the GPU)
  - [x] Verify GPU/drivers (RTX 3090, driver 591.86, CUDA 13.1)
  - [x] Install Python 3.12 alongside the system Python (3.14 doesn't support PyTorch+CUDA yet)
  - [x] Create the project folder `finetune-support-bot/`
  - [x] Create a `.venv` virtual environment with Python 3.12
  - [x] Install PyTorch with CUDA 12.8 (`torch-2.11.0+cu128`)
  - [x] Install Unsloth and confirm it detects the GPU (RTX 3090, `torch.cuda.is_available()` = True)
- [x] **2. Core concepts** (explained in conversation before each code block: pretrained vs. instruct models, why fine-tuning/LoRA/QLoRA are efficient, instruction dataset format and tokenization)
- [x] **3. Choose and download the base model** (Qwen2.5-3B-Instruct 4-bit via Unsloth — script [01_test_base_model.py](01_test_base_model.py), "before" responses recorded)
- [x] **4. Build the dataset** (script [02_build_dataset.py](02_build_dataset.py) — 128 examples, 14 categories: returns, shipping, damaged items, warranty, payments, invoicing, coupons, complaints, out-of-domain; split into `data/train.jsonl` / `data/val.jsonl`)
- [x] **5. Training script** (script [03_train.py](03_train.py) — LoRA r=16, 8 epochs, ~2.5 min on the RTX 3090. Train loss 2.9→0.02, eval_loss 1.38→0.07. Adapter saved to `adapter/`)
- [x] **6. Evaluation** (script [04_evaluate.py](04_evaluate.py)) — the fine-tuned model answers with TiendaNova's exact policies (the base model gave generic or hallucinated answers, e.g. mentioning "Alibaba Cloud"/"Facebook"). Limitation found and confirmed after iterating the dataset (added matched "within/past the deadline" example pairs, same template, only the day count changed): the model still doesn't reliably learn the numeric comparison against the 30-day threshold, even with near-identical examples in the training set. Documented as a known limitation in [README.md](README.md) instead of chasing it further — the correct fix is a deterministic date check, not more fine-tuning.
- [x] **7. Interactive demo** (script [05_demo.py](05_demo.py) — Gradio ChatInterface, running at http://127.0.0.1:7860, tested end-to-end with gradio_client)
- [ ] **8. Publish the project**
  - [x] Local git repo initialized + first commit (code + README + dataset; `adapter/` and `.venv/` excluded via `.gitignore` — the adapter is ~120MB, over GitHub's 100MB per-file limit, so it goes to Hugging Face Hub instead)
  - [ ] Create a GitHub repo and push
  - [ ] Create a Hugging Face account and upload the adapter + model card
  - [ ] Prepare a 3-4 sentence summary of the project for interviews

## Notes / decisions made

- Actual GPU: RTX 3090 24GB (more headroom than the originally planned 12GB).
- Using Python 3.12 inside `.venv` because PyTorch doesn't yet publish CUDA wheels for Python 3.14 (CPU-only) as of Aug 2026.
- `pip install unsloth trl peft accelerate bitsandbytes` with no version pins failed: pip's resolver backtracked hundreds of versions down to packages that don't build on Python 3.12. Fix: install with exact pinned versions (unsloth 2026.8.19, trl 0.24.0 — the max version unsloth accepts, not 1.10.0 — peft 0.20.0, accelerate 1.14.0, bitsandbytes 0.50.1, transformers 5.5.0, datasets 4.3.0, huggingface_hub 1.28.0).
- PyTorch failed to load (`OSError` importing `c10.dll`) due to a missing Microsoft Visual C++ Redistributable on Windows. Installed from https://aka.ms/vs/17/release/vc_redist.x64.exe, which fixed it.
- Training data uses the `prompt`/`completion` format (not `messages`) because this exact Unsloth/trl version combo (2026.8.19 / 0.24.0) has a bug where its patched `SFTTrainer` injects a broken `eos_token` placeholder when using conversational "messages" datasets — also fixed by importing `unsloth` before `trl`/`transformers` (order matters, per Unsloth's own warning).
- The Gradio demo appeared to hang after loading the model — it hadn't actually hung, the "Running on local URL" message just wasn't captured by output redirection on Windows. Confirmed the server was up via a direct HTTP request and a `gradio_client` test call.
