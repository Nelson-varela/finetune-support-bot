# Customer Support Assistant — LoRA/QLoRA Fine-Tuning

Learning project: fine-tuning a small LLM (Qwen2.5-3B-Instruct) into a
specialized support assistant for **TiendaNova**, a fictional online
electronics store, using LoRA/QLoRA with
[Unsloth](https://github.com/unslothai/unsloth) on a local GPU.

Note: the training data and the bot's conversations are in **Spanish**,
since TiendaNova is a Spanish-speaking business. The code, comments and
docs are in English for portfolio readability.

## Why this project

A portfolio piece aimed at a first job in AI/ML: a well-documented
fine-tune of a small model, with a custom dataset, honest evaluation
(including its limitations), and a working demo, trained in under 3
minutes on a consumer GPU.

## Stack

- **Base model:** `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (4-bit)
- **Method:** LoRA (r=16) on top of QLoRA, via Unsloth + `trl.SFTTrainer`
- **Hardware:** local GPU (RTX 3090, 24GB) — the fine-tune comfortably fits in 8-12GB
- **Dataset:** 128 custom prompt/completion examples across 14 support categories

## Project structure

| File | What it does |
|---|---|
| [01_test_base_model.py](01_test_base_model.py) | Tests the base model with no fine-tuning ("before") |
| [02_build_dataset.py](02_build_dataset.py) | Builds the dataset (`data/train.jsonl`, `data/val.jsonl`) |
| [03_train.py](03_train.py) | Trains the LoRA adapter and saves it to `adapter/` |
| [04_evaluate.py](04_evaluate.py) | Compares base vs. fine-tuned responses ("before/after") |
| [05_demo.py](05_demo.py) | Interactive Gradio demo |
| [PLAN.md](PLAN.md) | Step-by-step project log |

## How to run it

```powershell
.\.venv\Scripts\python.exe 02_build_dataset.py   # builds the dataset
.\.venv\Scripts\python.exe 03_train.py           # trains (~2-3 min on an RTX 3090)
.\.venv\Scripts\python.exe 04_evaluate.py         # before/after comparison
.\.venv\Scripts\python.exe 05_demo.py             # demo at http://127.0.0.1:7860
```

## Results

Fine-tuning brought training loss down from 2.9 to 0.02 over 8 epochs
(~2.5 min). The model went from giving generic (or outright hallucinated —
the base model mentioned "Alibaba Cloud" and "Facebook" at one point)
answers to responding with TiendaNova's exact policies: return windows,
shipping policy, warranty, handling damaged products, and it stays in
character on out-of-domain questions.

## Known limitation: numeric threshold reasoning

The model **did not reliably learn to compare numbers against the 30-day**
return policy threshold. Example: asked "I bought it 35 days ago, can I
return it?" (which should be rejected as past the window), the model
sometimes responds as if it were still within the window — even after
seeing a near-identical example during training.

This is **not an implementation bug**: it's a known limitation of
fine-tuning on a small dataset (~100-150 examples) over a 3B model — the
model learns tone, vocabulary and response structure very well, but exact
numeric comparison needs far more examples (or isn't the right approach
at all).

**The correct production fix isn't "more fine-tuning"**: return eligibility
should be computed with a deterministic function (comparing the actual
order date against today) and the result passed to the model already
computed — not trusting the LLM to count and compare days itself.
Fine-tuning is the right tool for teaching tone, format and qualitative
policy; not exact arithmetic.

## Possible next steps

- Publish the adapter on Hugging Face Hub
- Integrate an order-date verification function (tool calling) instead of
  relying on the model's day-counting
- Expand the dataset with more boundary examples if exploring the numeric
  reasoning problem further is of interest
