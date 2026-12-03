# Meridian.AI Architecture

Meridian.AI is a pretrained base model plus a continual-training system around it. There
is no custom network architecture. Earlier docs described a from-scratch Sparse-MoE model
in `meridian/model/`; it was never the deployed model, and it was removed in commit
`d17560d1`. A from-scratch track is still planned separately in
[BASE_MODEL_PLAN.md](BASE_MODEL_PLAN.md).

## The model: Qwen3-0.6B-Base

| Specification | Value |
|:---|:---|
| Base checkpoint | [`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base) |
| Class | `Qwen3ForCausalLM` (stock `transformers`, no remote code) |
| Parameters | 596M total, 440M excluding embeddings |
| Layers | 28 decoder blocks, pre-norm (RMSNorm) |
| Hidden size / FFN | 1,024 / 3,072 (SwiGLU) |
| Attention | GQA: 16 query heads, 8 KV heads, head dim 128, QK-norm |
| Position encoding | RoPE, θ = 1,000,000 |
| Context | 32,768 tokens (trained at 256 in Meridian) |
| Vocabulary | 151,936 (byte-level BPE), embeddings tied to the LM head |
| Pretraining | ~36T tokens, 119 languages (per Qwen) |

Why this base, over the previous Qwen2.5-0.5B and the newer Qwen3.5-0.8B: see the
[README](../README.md#whats-new-in-v110). In short: it is stronger than Qwen2.5 at the same
size, it stays a plain dense transformer (efficient CPU training, unlike Qwen3.5's linear
attention), and it is the family Windows ML compiles for the Snapdragon NPU.

## What training changes

Of the 596M parameters, **440M are trained**: all attention, MLP and norm weights. The tied
embedding / LM-head matrix is frozen (`FREEZE_EMBEDDINGS=1`). On top of the language-model
loss, Elastic Weight Consolidation adds

```
L_EWC = (λ / 2) · Σ_i F_i · (θ_i − θ*_i)²
```

over the 8% of weights with the highest diagonal Fisher information `F_i` from the previous
run. `θ*` are their values at the end of that run, and `λ = 200`. The EWC gradient is
applied directly to `.grad` instead of through autograd, which avoids building a graph over
hundreds of millions of parameters.

## System components

```
            ┌──────────────── GitHub Actions (hourly, CPU) ────────────────┐
 HF Hub ───►│ train.py                                                     │───► HF Hub
 checkpoint │  ├─ base-model check (meridian_meta.json) → resume / switch  │  checkpoint
            │  ├─ meridian/data/pipeline.py  25 streams → (prompt, answer) │
            │  ├─ meridian/training/trainer.py  Adafactor, budget, guards  │
            │  └─ meridian/training/ewc.py      Fisher → ewc_state.pt      │
            └──────────────────────────────────────────────────────────────┘
                                         │ checkpoint
                                         ▼
            ┌────────────────── Snapdragon X laptop ───────────────────────┐
            │ scripts/npu_export.py  winml build → w8a16 QNN bundle        │
            │ scripts/npu_chat.py    onnxruntime-genai + QNN → Hexagon NPU │
            └──────────────────────────────────────────────────────────────┘
```

| Module | Role |
|:---|:---|
| `train.py` | Orchestration: base check, model setup, data, trainer, save, cursor |
| `meridian/data/pipeline.py` | Streaming curriculum, prompt/answer split, label + mask construction |
| `meridian/data/corpus.py` | Pre-tokenized `uint16` corpus builder (from-scratch track) |
| `meridian/training/trainer.py` | Training loop, LR schedule, RAM guards, time budget, Comet |
| `meridian/training/ewc.py` | Fisher estimation, top-k pruning, penalty + gradient |
| `meridian/finance_qa.py` | 24-question finance probe, shared by CPU and NPU eval |
| `meridian/model/__init__.py` | `build_smoke_model()`: tiny Qwen-family model for tests |

## Checkpoint layout

```
checkpoint/
├── model.safetensors       # weights (fp32)
├── config.json             # Qwen3 config
├── generation_config.json
├── tokenizer.json, tokenizer_config.json, ...
├── meridian_meta.json      # {"base_model": "...", "dtype": "float32"}
├── trainer_state.pt        # global_step, best_loss
├── ewc_state.pt            # Fisher top-k + anchor values
├── dataset_state.json      # data-stream cursor (also committed to git)
└── comet_experiment.json   # continuous Comet experiment key
```
