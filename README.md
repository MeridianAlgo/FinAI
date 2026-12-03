# Meridian.AI — Continual-Learning Finance LLM

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Base Model](https://img.shields.io/badge/Base-Qwen3--0.6B--Base-success.svg)](https://huggingface.co/Qwen/Qwen3-0.6B-Base)
[![Training](https://img.shields.io/badge/Training-Hourly_CI-orange.svg)](https://github.com/MeridianAlgo/FinAI/actions)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-meridianal%2FFinAI-yellow.svg)](https://huggingface.co/meridianal/FinAI)
[![NPU](https://img.shields.io/badge/Runs_on-Snapdragon_NPU-red.svg)](docs/npu.md)
[![Version](https://img.shields.io/badge/version-1.1.0-brightgreen.svg)](docs/CHANGELOG.md)

Meridian.AI is a finance-specialized language model that trains itself every hour on free
GitHub Actions runners. It continually fine-tunes **Qwen3-0.6B-Base** on a weighted mix of
a curated mix of finance, math and instruction datasets, and uses **Elastic Weight Consolidation (EWC)**
to keep what the base model already knows. The trained model runs locally on a
**Snapdragon X Hexagon NPU** ([docs/npu.md](docs/npu.md)).

**Model checkpoints:** [huggingface.co/meridianal/FinAI](https://huggingface.co/meridianal/FinAI) (subfolder `checkpoint/`)

> **v1.1.0 changes the base model** from Qwen2.5-0.5B to Qwen3-0.6B-Base, and makes
> training roughly 20x faster by dropping software-emulated bfloat16. The first CI run
> after the upgrade restarts from the new base. See [what changed and why](#whats-new-in-v110).

---

## Contents

- [What's new in v1.1.0](#whats-new-in-v110)
- [Quick start](#quick-start)
- [Inference](#inference): Python / Hub, and on the Snapdragon NPU
- [How training works](#how-training-works)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Troubleshooting](#troubleshooting)
- [Disclaimer](#disclaimer)

---

## What's new in v1.1.0

| Change | Before | After | Why |
|:---|:---|:---|:---|
| Base model | Qwen2.5-0.5B | **Qwen3-0.6B-Base** | Stronger base at the same scale; has an NPU compile path |
| Training dtype (CI) | bfloat16 | **float32** | The runner CPU has no bf16 hardware: 1.0 → 27 tok/s measured on CI |
| Data loading | streamed during training | **prefetched, streams closed** | RAM 13–14.5 GB → 8 GB flat; 27 → **70 tok/s** |
| Effective batch | 2 | **8** | Batch-1/2 updates were noisy enough (grad norm ~170) to erode base knowledge |
| Loss | on every token | **answers only** | Training on prompt text is drift with nothing to learn |
| EOS handling | **masked out (bug)** | trained | Qwen's pad id equals its EOS id; the old pipeline masked every EOS, so the model never learned to stop |
| Embeddings | trained | **frozen** | 156M fewer trainable params, ~0.6 GB fewer fp32 grads, less drift |
| Run length | hard `timeout` kill | **60-min budget**, clean stop | A timeout kill used to lose the whole run |
| Data mix | weights flattened (bug) | **weights honoured** | One-word sentiment labels were ~78% of samples |
| Fisher (EWC) | reopened all streams | **recent training windows** | 15.1 GB peak on a 16 GB runner; NaN risk with answer-only loss |
| Local inference | CPU only | **Hexagon NPU** | `scripts/npu_export.py` + `scripts/npu_chat.py` |

**Base model comparison** (base checkpoints, from the
[Qwen3 technical report](https://arxiv.org/abs/2505.09388)):

| Benchmark | Qwen2.5-0.5B | Qwen3-0.6B-Base |
|:---|---:|---:|
| MMLU | 47.5 | **52.8** |
| GSM8K (math) | 41.6 | **59.6** |
| Pretraining tokens | 18T | **36T** |

Qwen3.5-0.8B-Base was also considered and rejected for now. Three-quarters of its layers are
Gated-DeltaNet linear attention, which has no fused CPU kernels (slow to train on CI). It also
bundles a vision tower Meridian would never use, and Windows ML has no NPU recipe for it.

**Why the old fine-tune was not kept.** After ~37k optimizer steps it had seen ~19M
tokens, 0.0001% of its base's pretraining. On the finance QA probe it scored 87.5% against
base Qwen2.5's 91.7%. With nothing measurable to lose, restarting from a stronger base is the
better trade. The old weights stay in the Hub repo's git history. Details:
[docs/BASE_MODEL_PLAN.md](docs/BASE_MODEL_PLAN.md).

---

## Quick start

```bash
git clone https://github.com/MeridianAlgo/FinAI.git
cd FinAI
pip install -r requirements.txt

# Plumbing check with a tiny random model (no downloads)
SMOKE_TEST=1 python train.py        # -> [OK] Smoke test passed!

pytest tests/ -q
```

---

## Inference

### Python (Hub checkpoint)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo, sub = "meridianal/FinAI", "checkpoint"
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=sub)
model = AutoModelForCausalLM.from_pretrained(repo, subfolder=sub, dtype=torch.float32)
model.eval()

prompt = "### Instruction:\nExplain the difference between yield to maturity and coupon rate.\n\n### Response:\n"
inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False,
                         repetition_penalty=1.1, eos_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

The checkpoint is a standard `Qwen3ForCausalLM`, so no `trust_remote_code` is needed. Use
the `### Instruction: / ### Response:` format it is trained on. Since v1.1.0 the model is
trained to emit EOS, so the heavy `repetition_penalty=1.3` / `no_repeat_ngram_size=3`
workaround older docs recommended should not be needed once the new checkpoint has trained
for a while.

### On a Snapdragon X laptop (Hexagon NPU)

```powershell
python scripts\npu_export.py --from-hub     # compile once -> .\npu_bundle (w8a16)
python scripts\npu_chat.py                  # chat on the NPU
python scripts\npu_chat.py --eval           # finance QA score, on the NPU
```

`npu_chat.py` exits with an error rather than fall back to the CPU. Environment setup
(an x64 build venv and an ARM64 runtime venv) is in **[docs/npu.md](docs/npu.md)**. The NPU
is for inference only: it cannot train (no backward pass), so training stays on CI.

---

## How training works

```
Every hour (GitHub Actions, ubuntu-latest: 4 vCPU EPYC, 16 GB RAM)
│
├── Pull checkpoint/ from meridianal/FinAI
├── train.py
│     • Resume the checkpoint — or, if it came from a different BASE_MODEL,
│       retire it and start from the new base
│     • Stream 9 datasets (sampled by weight), format as Instruction/Response
│     • Adafactor, fp32, effective batch 8, answer-only loss, embeddings frozen
│     • EWC penalty anchors the top-8% most important weights from previous runs
│     • Stop at 60 min (clean, at a step boundary) → compute Fisher → save
├── Upload checkpoint/ (+ model card) to the Hub
├── Generation smoke test
└── Commit dataset_state.json (the data-stream cursor)
```

Every run prints a header and a **cascade check** (the first batch's loss). Comet ML, if
`COMET_API_KEY` is set, gets one continuous experiment across runs: `loss`, `perplexity`,
`ewc_loss`, `lr`, `grad_norm` and **`tokens_per_sec`**. The old bf16 setup ran at 1.0 tok/s;
v1.1.0 measured **70 tok/s** at 256-token examples. v1.2.0 trains on 768-token examples at **46 tok/s**: ~68 optimizer steps (~168k tokens) per 60-minute run, with RAM flat at ~9.5 GB.

To test a config change without touching the live checkpoint, dispatch the workflow on a
branch with `dry_run: true`; see [training_pipeline.md](docs/training_pipeline.md#dry-runs).

Full pipeline, memory model and failure handling: [docs/training_pipeline.md](docs/training_pipeline.md).

---

## Configuration

Everything is an environment variable; CI values live in
[.github/workflows/train.yml](.github/workflows/train.yml). The ones that matter most:

| Variable | CI value | Meaning |
|:---|:---|:---|
| `BASE_MODEL` | `Qwen/Qwen3-0.6B-Base` | Base model; changing it triggers a clean restart |
| `DTYPE` | `float32` | Use `bfloat16` only on CPUs with native bf16 (AVX512-BF16/AMX) |
| `TRAIN_TIME_BUDGET_MIN` | `60` | Stop cleanly after N minutes (0 = no budget) |
| `MAX_STEPS` | `200` | Upper bound on optimizer steps per run |
| `BATCH_SIZE` × `GRAD_ACCUM` | `1` × `8` | Effective batch 8 |
| `LEARNING_RATE` | `3e-5` | Peak LR (per-run warmup + cosine) |
| `BLOCK_SIZE` | `768` | Max tokens per example (longer instruction examples are skipped) |
| `LOSS_ON_PROMPT` | `0` | `1` = also train on instruction text |
| `FREEZE_EMBEDDINGS` | `1` | Freeze the tied embedding / LM-head matrix |
| `USE_EWC` / `EWC_LAMBDA` | `1` / `200` | EWC on/off and strength |

All variables, including the RAM guards and dataset controls:
[docs/training_pipeline.md#environment-variables](docs/training_pipeline.md#environment-variables).

---

## Evaluation

```bash
python scripts/evaluate_model.py          # checkpoint vs its base: perplexity, generation, finance QA
python scripts/npu_chat.py --eval         # finance QA on the NPU (Snapdragon X)
```

The finance QA probe is 24 factual questions graded by keywords
([meridian/finance_qa.py](meridian/finance_qa.py)), with greedy decoding for reproducibility.
Pre-v1.1.0 results (Qwen2.5 era): fine-tune 87.5% vs base 91.7%, perplexity 4.84 vs 5.00. These
are kept in the [CHANGELOG](docs/CHANGELOG.md). New numbers will be posted once the Qwen3
checkpoint has trained.

---

## Repository structure

```
FinAI/
├── train.py                     # Entry point: resume / base switch, data, train, save
├── meridian/
│   ├── data/pipeline.py         # Streaming dataset mix, labels, collate
│   ├── data/corpus.py           # Pre-tokenized corpus builder (from-scratch track)
│   ├── training/trainer.py      # Adafactor/AdamW loop, RAM guards, time budget, Comet
│   ├── training/ewc.py          # Elastic Weight Consolidation (top-k Fisher)
│   ├── finance_qa.py            # Finance QA probe set (shared by CPU + NPU eval)
│   └── model/__init__.py        # Tiny Qwen-family model for tests
├── scripts/
│   ├── npu_export.py            # Compile a checkpoint for the Hexagon NPU
│   ├── npu_chat.py              # Chat / eval on the NPU
│   ├── evaluate_model.py        # Checkpoint vs base evaluation
│   ├── seed_hf_repo.py          # Reseed the Hub repo from BASE_MODEL (CI seed job)
│   ├── benchmark_cpu.py         # CI-runner throughput sweep
│   ├── build_tokenizer.py / build_shards.py / validate_datasets.py   # corpus tooling
│   └── ...                      # download / diagnose / cleanup helpers
├── docs/
│   ├── npu.md                   # Running on the Snapdragon NPU
│   ├── training_pipeline.md     # Pipeline, memory model, all env vars
│   ├── setup_and_usage.md       # Install, inference, local training
│   ├── architecture.md          # Model + training-system architecture
│   ├── BASE_MODEL_PLAN.md       # Throughput diagnosis + from-scratch track
│   └── CHANGELOG.md
├── tests/                       # pytest: model, trainer, EWC, labels, time budget
└── .github/workflows/train.yml  # Hourly training
```

---

## Troubleshooting

**Training is slow / `tokens_per_sec` ≈ 1.** `DTYPE` is `bfloat16` on a CPU without native
bf16. Set `DTYPE=float32`.

**`[SWITCH] Checkpoint was trained from ... Starting fresh`.** `BASE_MODEL` differs from the
base recorded in `checkpoint/meridian_meta.json` (or inferred from `config.json`). This is
expected exactly once after changing the base. The old files are moved to
`checkpoint_retired/`.

**Run ends with `[BUDGET] ... Stopping cleanly`.** Normal. The 60-minute budget was reached,
so Fisher and the checkpoint are saved next.

**Exit code 143 / `[GUARD]` / `[THROTTLE]`.** RAM pressure on the 16 GB runner. Lower
`BLOCK_SIZE` (e.g. 192) or `SOFT_RAM_GB`. fp32 costs ~2 GB more than bf16 for weights and
grads; freezing embeddings gives ~0.6 GB of that back.

**HuggingFace 429.** Shared Actions IPs get rate-limited. Loads retry with backoff and fall
back to the cached copy in `HF_HOME` (cached between runs by `actions/cache`).

**NaN loss.** Bad batches are skipped automatically; if persistent, try
`LEARNING_RATE=1e-5 USE_EWC=0`.

**NPU problems.** See [docs/npu.md#troubleshooting](docs/npu.md#troubleshooting).

---

## Contributing

`pytest tests/ -q`, `black .`, `ruff check . --fix`, then a PR against `main` with a
conventional-commit message.

## Disclaimer

Meridian.AI is an experimental research project on continual learning for financial NLP.
Outputs may be wrong. **Nothing generated by this model constitutes financial advice. Do
not use outputs to make real financial decisions or execute trades.**
